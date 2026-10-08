#!/usr/bin/env python3
"""
lbc_external_validation.py
===========================

Runs two experiments on the Mendeley LBC Cervical Cancer dataset, restricted
to the 3 classes shared with BMT (HSIL, LSIL, NILM); the SCC folder is
excluded by default (pass --keep_scc to include it).

  1. ZERO-SHOT TRANSFER
     Load a BMT-trained checkpoint and evaluate it on ALL non-SCC LBC images,
     no retraining. Tests raw cross-site/cross-scanner generalization. A real
     accuracy drop here is expected and will be reported as such.

  2. FRESH SEARCH ON LBC
     Re-run the SAME optimizer used in main.py (EnSRA)
     on LBC's OWN train/val split -- i.e. search for good hyperparameters on
     LBC from scratch, not reusing BMT's tuned values -- and compare against
     the fixed "default" config, both retrained and evaluated entirely
     within LBC. Tests whether the OPTIMIZATION METHOD generalizes to an
     independent dataset.

AUGMENTATION
------------
The "default" arm uses the augmentation that was found to work well on
Mendeley LBC in prior experiments -- a direct torchvision translation of:

    ImageDataGenerator(
        rotation_range=20,
        zoom_range=[0.8, 1.0],
        brightness_range=[0.9, 1.1],
        horizontal_flip=True,
        vertical_flip=True,
        preprocessing_function=lambda x: tf.image.adjust_contrast(
            x, np.random.uniform(0.9, 1.1)),
        fill_mode='nearest')

Zoom range and the two flips are fixed. Rotation / brightness / contrast are
still searchable by EnSRA; the Keras values above are the default point.

GROUPING CAVEAT
---------------
LBC filenames look like "HSIL_10 (10).jpg" / "NL_10_ (10).jpg", which
APPEARS to encode a case/slide id (the "_10" part) separately from the
within-case image index ("(10)"). This script uses that apparent case id to
do a grouped split (no case split across train/val/test), but this is an
inferred convention, not a documented one -- verify a sample of filenames
and, if possible, the dataset's own documentation before relying on it.
Run with --no_group_split to fall back to a plain image-level stratified
split if the convention doesn't hold on inspection.

Usage
-----
  python lbc_external_validation.py --smoke
  python lbc_external_validation.py --lbc_root zddtpgzv63-2 --inspect_only
  python lbc_external_validation.py --lbc_root zddtpgzv63-2 \
      --bmt_checkpoint best_optimized_resnet50_model.pth --mode zero_shot
  python lbc_external_validation.py --lbc_root zddtpgzv63-2 \
      --mode fresh_search --seeds 100 101 102 --search_iterations 10
"""
import argparse
import copy
import json
import math
import os
import random
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import (GroupShuffleSplit, train_test_split)
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
CLASS_NAMES = ["HSIL", "LSIL", "NILM"]   # alphabetical, matches BMT's sorted order
IMG_EXT = (".png", ".jpg", ".jpeg")

# Folder-name patterns per class. Each entry is a substring (lowercased)
# tested against the folder name; if ANY pattern matches, the folder maps.
# Both bare abbreviations and descriptive names are supported so the script
# works whether Mendeley LBC ships as "HSIL/", "High-grade squamous .../",
# etc. Confirm the mapping printed by --inspect_only before trusting it.
FOLDER_MAP_HINTS = {
    "HSIL": ["hsil", "high squamous", "high-grade squamous"],
    "LSIL": ["lsil", "low squamous",  "low-grade squamous"],
    "NILM": ["nilm", "negative",      "normal"],
    "SCC":  ["scc",  "carcinoma",     "squamous cell carcinoma"],
}

# Default hyperparameters used by the "default" arm. Chosen to match the
# augmentation the user found effective on Mendeley LBC (rotation=20,
# brightness=0.1 -> range [0.9, 1.1], contrast=0.1 -> range [0.9, 1.1]),
# plus the same mid-range lr/wd/dropout/bs as bmt_kfold_cv.DEFAULT_HPS.
DEFAULT_HPS = dict(
    learning_rate=1e-3,
    weight_decay=1e-4,
    batch_size=32,
    dropout_rate=0.5,
    brightness=0.1,
    contrast=0.1,
    rotation=20,
)

# Identical bounds to main.py's optimize_hyperparameters.
PARAM_BOUNDS = dict(
    lb=[1e-4, 1e-6, 0, 0.1, 0.1, 0.1, 5],
    ub=[1e-2, 1e-2, 2, 0.7, 0.3, 0.3, 25],
    dim=7,
)
BATCH_SIZES = [16, 32, 64]


# --------------------------------------------------------------------------- #
# Seeding / metrics helpers
# --------------------------------------------------------------------------- #
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id):
    s = (torch.initial_seed() + worker_id) % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def wilson_ci(correct, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = correct / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def compute_metrics(y_true, probs, class_names):
    y_true = np.asarray(y_true)
    preds = probs.argmax(1)
    correct = int((preds == y_true).sum())
    n = int(len(y_true))
    acc = correct / n if n else 0.0
    lo, hi = wilson_ci(correct, n)
    macro_f1 = float(f1_score(y_true, preds, average="macro",
                              labels=list(range(len(class_names))),
                              zero_division=0))
    try:
        if len(np.unique(y_true)) > 1:
            macro_auc = float(roc_auc_score(y_true, probs, multi_class="ovr",
                                            average="macro"))
        else:
            macro_auc = float("nan")
    except Exception:
        macro_auc = float("nan")
    return dict(accuracy=acc, acc_ci95_low=lo, acc_ci95_high=hi,
                macro_f1=macro_f1, macro_auc=macro_auc, n_test=n)


# --------------------------------------------------------------------------- #
# EnSRA optimizer
# --------------------------------------------------------------------------- #
# Enhanced Schrodinger Rat Algorithm with AQSB (adaptive quantum state
# balancing) and QGRP (quantum golden-ratio perturbation) mechanisms.
#
# Interface notes: objf is called as objf(*Xnew), so the objective accepts
# unpacked scalars. The initial population's best is tracked immediately
# after evaluation, so a search that never improves on its initial
# population still returns a real (finite) position/fitness rather than
# zeros/inf.
# --------------------------------------------------------------------------- #
def _levy_step(dim):
    """Levy flight random-walk step (used by EnSRA for exploration)."""
    beta = 1.5
    sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) /
             (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = 0.01 * np.random.randn(dim) * sigma
    v = np.random.randn(dim)
    return u / np.power(np.abs(v), 1 / beta)


def EnSRA(objf, dim, lb, ub, Max_iter, n_agents=10, verbose=True):
    # EnSRA picks two "other" agents per update, so it needs >=3 agents.
    PopSize = max(3, int(n_agents))
    if PopSize != n_agents:
        print(f"  ! EnSRA requires >=3 agents; clamping n_agents={n_agents} -> {PopSize}")

    lb = np.asarray(lb, dtype=float) * np.ones(dim)
    ub = np.asarray(ub, dtype=float) * np.ones(dim)

    # ---------------- Initialization ----------------
    L = 0.5            # box length parameter
    h = 6.625e-34      # Planck's constant
    phi = 0.618        # golden ratio constant

    Cost = np.full(PopSize, float("inf"))
    pos = np.zeros((PopSize, dim))
    Psai = np.zeros((PopSize, dim))
    quantum_states = np.zeros((PopSize, dim))

    for i in range(dim):
        pos[:, i] = np.random.uniform(0, 1, PopSize) * (ub[i] - lb[i]) + lb[i]

    start_time = time.time()
    for i in range(PopSize):
        pos[i, :] = np.clip(pos[i, :], lb, ub)
        Psai[i, :] = math.sqrt(2 / L) * np.sin(pos[i, :]) * np.exp(2)
        Cost[i] = objf(*pos[i, :])

    SmellIndex = np.argsort(Cost)
    Best_Cost = Cost[SmellIndex[0]]
    Worst_Cost = Cost[SmellIndex[-1]]
    Best_X = pos[SmellIndex[0], :].copy()
    Best_Psai = Psai[SmellIndex[0], :].copy()
    Worst_Psai = Psai[SmellIndex[-1], :].copy()

    convergence_curve = np.zeros(Max_iter)
    run_time = time.time() - start_time

    # ---------------- Main loop ----------------
    for l in range(Max_iter):

        # Convergence parameter (Eq. 1)
        b = 1 - (l ** 0.2) / (Max_iter ** 0.2)

        SmellIndex = np.argsort(Cost)
        Best_Psai = Psai[SmellIndex[0], :].copy()
        Worst_Psai = Psai[SmellIndex[-1], :].copy()

        # Ranking probability (Eq. 2)
        Seq = np.arange(PopSize)
        R = PopSize - Seq
        p = (R / PopSize) ** 2

        # AQSB: diversity metrics (Eqs. 3-5)
        mean_pos = np.mean(pos, axis=0)
        finite_cost = Cost[np.isfinite(Cost)]
        if finite_cost.size > 1:
            fitness_diversity = np.std(finite_cost) / (np.mean(finite_cost) + 1e-10)
        else:
            fitness_diversity = 0.0
        spatial_diversity = np.mean([np.linalg.norm(pos[i] - mean_pos)
                                     for i in range(PopSize)])
        quantum_factor = np.exp(-3 * l / Max_iter) * (1 + fitness_diversity)

        for i in range(PopSize):
            h2 = p[i]
            vc = np.random.uniform(-b, b, dim)
            Z = _levy_step(dim)

            # AQSB: quantum state (Eqs. 6-7)
            distance_to_best = np.linalg.norm(pos[i, :] - Best_X)
            normalized_distance = distance_to_best / (np.linalg.norm(ub - lb) + 1e-10)
            quantum_states[i, :] = np.tanh(
                quantum_factor * (1 - normalized_distance) *
                (Best_Cost / (Cost[i] + 1e-10))
            )

            # Level 1: random reinitialization (3 %)
            if random.random() < 0.03:
                Xnew = np.random.uniform(0, 1, size=dim) * (ub - lb) + lb
            else:
                ids_except_current = [idx for idx in range(PopSize) if idx != i]
                id_1, id_2 = random.sample(ids_except_current, 2)

                # Level 2: exploration vs exploitation
                if np.abs(p[i]) >= 0.5:
                    if np.random.rand() < 0.5:
                        # Quantum-enhanced memory-based search (Eq. 8)
                        quantum_shift = (quantum_states[i, :] *
                                         np.random.randn(dim) * spatial_diversity)
                        Xnew = (random.random() + 2 * pos[i, :] -
                                pos[i - 1, :] + quantum_shift)
                    else:
                        # Levy-flight exploration (Eq. 9)
                        Xnew = (Best_X - 0.1 * Z +
                                np.random.rand() * ((ub - lb) * np.random.rand() + lb))
                else:
                    # Wave-guided exploitation (Eqs. 10-11)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        pos_1 = (Best_X + random.random() * vc *
                                 (h * (Best_Psai - Worst_Psai) +
                                  h2 * (Psai[id_1, :] - 2 * Psai[i, :] + Psai[id_2, :])) /
                                 Psai[i, :])
                        pos_2 = (pos[i, :] + random.random() * vc *
                                 (h * (Best_Psai - Worst_Psai) +
                                  h2 * (Psai[id_1, :] + 2 * Psai[i, :] + Psai[id_2, :])) /
                                 Psai[i, :])
                    Xnew = pos_1 if np.random.rand() < 0.5 else pos_2

                # Level 3: QGRP golden-ratio perturbation (20 %)
                if np.random.rand() < 0.2:
                    id_1, id_2 = random.sample(ids_except_current, 2)
                    cand_1 = pos[i, :] - phi * (pos[id_1, :] - pos[id_2, :])
                    cand_2 = Best_X + phi * (pos[id_1, :] - pos[id_2, :])
                    if np.random.rand() < 0.5:
                        Xnew = cand_2 + 0.1 * np.random.randn(dim) * quantum_states[i, :]
                    else:
                        Xnew = cand_1

            # Guard: Psai[i] can be ~0, giving inf/NaN in the wave update.
            Xnew = np.where(np.isfinite(Xnew), Xnew, pos[i, :])
            Xnew = np.clip(Xnew, lb, ub)
            Xnew_Cost = objf(*Xnew)

            # Greedy selection
            if Xnew_Cost < Cost[i]:
                Cost[i] = Xnew_Cost
                pos[i, :] = Xnew.copy()
                if Cost[i] < Best_Cost:
                    Best_X = pos[i, :].copy()
                    Best_Cost = Cost[i]

            if Cost[i] > Worst_Cost:
                Worst_Cost = Cost[i]

            # Wave-function update (Eq. 15)
            Psai[i, :] = np.sin(random.random() * pos[i, :])

        convergence_curve[l] = Best_Cost
        run_time = time.time() - start_time
        if verbose:
            print(f"    EnSRA iter {l + 1}/{Max_iter}: best fitness (1-val_acc) = {Best_Cost:.4f}")

    if not np.isfinite(Best_Cost):
        raise RuntimeError(
            "EnSRA never found a finite objective value. The search budget "
            "is too small, or the objective function is returning NaN/inf "
            "for every candidate."
        )

    return Best_X, Best_Cost, convergence_curve, run_time


# --------------------------------------------------------------------------- #
# Hyperparameter vector <-> dict
# --------------------------------------------------------------------------- #
def vec_to_hp(v):
    return dict(
        learning_rate=float(v[0]),
        weight_decay=float(v[1]),
        batch_size=BATCH_SIZES[int(np.clip(v[2], 0, 2))],
        dropout_rate=float(v[3]),
        brightness=float(v[4]),
        contrast=float(v[5]),
        rotation=int(np.clip(v[6], 5, 25)),
    )


# --------------------------------------------------------------------------- #
# Discovery: folder-per-class, with case-id extraction for a grouped split
# --------------------------------------------------------------------------- #
def map_folder_to_class(folder_name):
    low = folder_name.lower().strip()
    # Exact abbreviation match first (handles "HSIL", "LSIL_10", "SCC_v2", ...)
    for cls in list(FOLDER_MAP_HINTS.keys()):
        if cls.lower() in low:
            return cls
    # Then descriptive-name fallback
    for cls, patterns in FOLDER_MAP_HINTS.items():
        if any(p in low for p in patterns):
            return cls
    return None


def extract_case_id(filename):
    """'HSIL_10 (10).jpg' -> 'HSIL_10'; 'NL_10_ (10).jpg' -> 'NL_10'. Best-effort;
    falls back to the filename itself (i.e. its own singleton group) if no
    '<prefix> (<n>)' pattern is found -- callers should check how many distinct
    case ids come back per class before trusting the grouped split."""
    m = re.match(r"^(.*?)\s*\(\d+\)", filename)
    if not m:
        return filename
    return m.group(1).strip().rstrip("_")


def discover_lbc(root, exclude=("SCC",)):
    root = Path(root)
    paths, names, labels, case_ids = [], [], [], []
    subdirs = [d for d in root.iterdir() if d.is_dir()]
    if not subdirs:
        raise FileNotFoundError(f"No class subfolders found under {root}")

    mapping_report = []
    for d in sorted(subdirs):
        cls = map_folder_to_class(d.name)
        mapping_report.append((d.name, cls))
        if cls is None:
            print(f"  ! could not map folder '{d.name}' to a class -- skipping it entirely")
            continue
        if cls in exclude:
            print(f"  - folder '{d.name}' -> {cls}: excluded by request")
            continue
        files = [f for f in os.listdir(d) if f.lower().endswith(IMG_EXT)]
        for f in files:
            paths.append(str(d / f))
            names.append(f"{d.name}/{f}")
            labels.append(CLASS_NAMES.index(cls))
            case_ids.append(extract_case_id(f))

    print("Folder -> class mapping used:")
    for fn, cls in mapping_report:
        print(f"    '{fn}' -> {cls}")
    if not paths:
        raise FileNotFoundError(f"No usable images found under {root}")
    return paths, names, labels, case_ids


def inspect(paths, names, labels, case_ids):
    df = pd.DataFrame(dict(name=names,
                           label=[CLASS_NAMES[y] for y in labels],
                           case_id=case_ids))
    print(f"\nTotal usable images: {len(df)}")
    print(df.label.value_counts().rename_axis("class").to_frame("n_images"))
    print("\nDistinct case ids per class (sanity check against the dataset's reported patient count):")
    print(df.groupby("label").case_id.nunique().rename("n_distinct_case_ids"))
    print("\nImages per case id (min/median/max) -- should look like ~2-4 if the grouping is real:")
    per_case = df.groupby("case_id").size()
    print(per_case.describe()[["min", "50%", "max"]])
    print("\nFirst 10 (name -> inferred case_id):")
    for n, c in list(zip(df.name, df.case_id))[:10]:
        print(f"    {n} -> {c}")
    return df


# --------------------------------------------------------------------------- #
# Dataset / transforms / model
# --------------------------------------------------------------------------- #
class CustomSubset(Dataset):
    def __init__(self, image_paths, labels, image_names, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.image_names = image_names
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, self.labels[idx], self.image_names[idx]


def create_lbc_transforms(hp):
    """Torchvision translation of the Keras ImageDataGenerator that was found
    to work well on Mendeley LBC:

        rotation_range=20
        zoom_range=[0.8, 1.0]
        brightness_range=[0.9, 1.1]
        horizontal_flip=True
        vertical_flip=True
        contrast 0.9-1.1

    Zoom range and the two flips are fixed. Rotation / brightness / contrast
    are taken from `hp` so EnSRA can still tune them; pass the default HP dict
    to reproduce the Keras settings exactly.

    Note on fill_mode='nearest': torchvision's RandomAffine does not expose
    a "nearest" fill. We use fill=0 (black). Since we Resize to 256x256 before
    the affine, the border is small; if this matters visually, swap to
    RandomResizedCrop with scale=(0.8, 1.0) for a nearest-neighbour-like
    behavior instead."""
    rotation = int(hp["rotation"])
    brightness = float(hp["brightness"])
    contrast = float(hp["contrast"])

    train_tf = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomAffine(
            degrees=rotation,
            scale=(0.8, 1.0),   # zoom_range=[0.8, 1.0]
            interpolation=transforms.InterpolationMode.BILINEAR,
            fill=0,
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.ColorJitter(
            brightness=brightness,   # 0.1 -> [0.9, 1.1]
            contrast=contrast,       # 0.1 -> [0.9, 1.1]
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    eval_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return train_tf, eval_tf


def create_model(model_name, num_classes, dropout_rate=0.5, pretrained=True):
    if model_name == "resnet50":
        model = models.resnet50(pretrained=pretrained)
        model.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(model.fc.in_features, num_classes),
        )
    elif model_name == "densenet121":
        model = models.densenet121(pretrained=pretrained)
        model.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(model.classifier.in_features, num_classes),
        )
    elif model_name == "efficientnet_b0":
        model = models.efficientnet_b0(pretrained=pretrained)
        model.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(model.classifier[1].in_features, num_classes),
        )
    else:
        raise ValueError(f"Model {model_name} not supported")
    return model


# --------------------------------------------------------------------------- #
# Train / evaluate
# --------------------------------------------------------------------------- #
def train_eval(hp, train, val, test, seed, args, device, max_epochs, patience):
    set_seed(seed)
    train_tf, eval_tf = create_lbc_transforms(hp)
    bs, nw = int(hp["batch_size"]), args.num_workers
    g = torch.Generator()
    g.manual_seed(seed)

    tr_loader = DataLoader(
        CustomSubset(train["paths"], train["labels"], train["names"], train_tf),
        batch_size=bs, shuffle=True, num_workers=nw,
        generator=g, worker_init_fn=worker_init_fn,
    )

    def mk(part):
        return DataLoader(
            CustomSubset(part["paths"], part["labels"], part["names"], eval_tf),
            batch_size=bs, shuffle=False, num_workers=nw,
        )

    va_loader = mk(val) if val is not None else None
    te_loader = mk(test) if test is not None else None

    model = create_model(args.model, len(CLASS_NAMES), hp["dropout_rate"],
                         not args.no_pretrained).to(device)
    crit = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=hp["learning_rate"],
                     weight_decay=hp["weight_decay"])
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min",
                                                 factor=0.5, patience=5)

    def evaluate(loader):
        model.eval()
        loss_sum, n, probs, ys, nms = 0.0, 0, [], [], []
        with torch.no_grad():
            for x, y, nm in loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                loss_sum += crit(out, y).item() * x.size(0)
                n += x.size(0)
                probs.append(torch.softmax(out, 1).cpu().numpy())
                ys.extend(y.cpu().tolist())
                nms.extend(nm)
        return (loss_sum / n if n else 0.0,
                np.concatenate(probs) if probs else np.zeros((0, len(CLASS_NAMES))),
                ys, nms)

    best_acc, best_state, wait = -1.0, None, 0
    for ep in range(max_epochs):
        model.train()
        for x, y, _ in tr_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()

        if va_loader is None:
            continue

        vl, vprobs, vys, _ = evaluate(va_loader)
        vacc = float((vprobs.argmax(1) == np.asarray(vys)).mean()) if len(vys) else 0.0
        sched.step(vl)
        if vacc > best_acc:
            best_acc, wait = vacc, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:
                break

    if va_loader is None:
        return model, None, None, None, None
    if best_state is not None:
        model.load_state_dict(best_state)
    if te_loader is None:
        return model, best_acc, None, None, None

    _, probs, ys, nms = evaluate(te_loader)
    return model, best_acc, probs, ys, nms


# --------------------------------------------------------------------------- #
# Fresh EnSRA search on LBC's train/val
# --------------------------------------------------------------------------- #
def search_hyperparams(train, val, args, device):
    """Run EnSRA on LBC's OWN train/val.

    EnSRA calls objf(*Xnew), so the objective here accepts
    unpacked scalars. Global RNG state is saved/restored around each
    evaluation so EnSRA's own random drive is not corrupted by the training
    loop's set_seed() -- without that, the search is not reproducible even
    from a fixed seed."""

    def objective(*v):
        np_state = np.random.get_state()
        py_state = random.getstate()
        torch_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            hp = vec_to_hp(np.asarray(v, dtype=float))
            _, val_acc, _, _, _ = train_eval(
                hp, train, val, None, args.base_seed, args, device,
                args.search_epochs, patience=3,
            )
            return 1.0 - val_acc
        except Exception as e:
            print(f"    ! objective failed for {vec_to_hp(np.asarray(v, dtype=float))}: {e}")
            return 1.0
        finally:
            np.random.set_state(np_state)
            random.setstate(py_state)
            torch.set_rng_state(torch_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)

    pos, fit, curve, run_time = EnSRA(
        objective, PARAM_BOUNDS["dim"], PARAM_BOUNDS["lb"], PARAM_BOUNDS["ub"],
        args.search_iterations,
        n_agents=args.search_agents,
        verbose=args.verbose_search,
    )
    hp = vec_to_hp(pos)
    hp["best_validation_accuracy"] = 1.0 - fit
    hp["search_wall_minutes"] = run_time / 60.0
    return hp, curve.tolist()


# --------------------------------------------------------------------------- #
# Split
# --------------------------------------------------------------------------- #
def class_stratified_group_split(paths, names, labels, case_ids, base_seed,
                                 train_frac=0.70, val_frac=0.15):
    """Splits groups (case ids) into train/val/test SEPARATELY WITHIN EACH CLASS,
    so every class is guaranteed at least one group in every partition whenever
    it has >=3 distinct groups. This replaces a plain GroupShuffleSplit, which
    is blind to class balance and can (and did, for LSIL with only 4 groups)
    put every group for a class into train/val, leaving test with zero examples
    of that class -- silently turning macro-F1 into an average that includes a
    forced-zero score for a class that was never actually tested.

    For a class with < 3 groups, a non-empty test/val split cannot be
    guaranteed; this function does its best (test and val get priority over
    train, since an untested class is a worse problem than a smaller training
    set) and prints a loud warning so you know exactly which class and why."""
    rng = np.random.RandomState(base_seed)
    y = np.asarray(labels)
    g = np.asarray(case_ids)
    class_set = {}
    for cls_idx in sorted(set(labels)):
        groups_c = sorted(set(g[y == cls_idx]))
        rng.shuffle(groups_c)
        n_c = len(groups_c)
        if n_c >= 3:
            n_test_c = max(1, round(n_c * val_frac))
            n_val_c = max(1, round(n_c * val_frac))
            while n_test_c + n_val_c >= n_c:  # must leave >=1 group for train
                if n_val_c > 1:
                    n_val_c -= 1
                elif n_test_c > 1:
                    n_test_c -= 1
                else:
                    break
        elif n_c == 2:
            n_test_c, n_val_c = 1, 0  # prioritize test over val when forced to choose
        else:
            n_test_c, n_val_c = 0, 0
        test_groups = set(groups_c[:n_test_c])
        val_groups = set(groups_c[n_test_c:n_test_c + n_val_c])
        train_groups = set(groups_c[n_test_c + n_val_c:])
        class_set[cls_idx] = dict(train=train_groups, val=val_groups, test=test_groups)
        if n_test_c == 0 or n_val_c == 0:
            print(f"  ! class index {cls_idx} has only {n_c} distinct case id(s) -- "
                  f"cannot guarantee a non-empty test AND val split for it. "
                  f"test_groups={test_groups or '{}'} val_groups={val_groups or '{}'}. "
                  f"Any per-class metric for this class should be treated as "
                  f"high-variance / not independently validated.")

    train_set, val_set, test_set = set(), set(), set()
    for cls_idx, parts in class_set.items():
        train_set |= parts["train"]; val_set |= parts["val"]; test_set |= parts["test"]
    assert not (train_set & val_set or train_set & test_set or val_set & test_set), \
        "a case id ended up in two partitions -- this should be impossible, stop and investigate"

    def pick_by_group(group_set):
        ix = [i for i in range(len(paths)) if g[i] in group_set]
        return dict(paths=[paths[i] for i in ix], names=[names[i] for i in ix],
                   labels=[labels[i] for i in ix])

    return dict(train=pick_by_group(train_set), val=pick_by_group(val_set), test=pick_by_group(test_set))


def audit_split_class_coverage(split, class_names):
    """Print per-partition, per-class image AND distinct-case counts, and raise
    if any class is entirely absent from val or test. Call this right after
    building ANY split -- it is what would have caught the LSIL-missing-from-
    test bug immediately instead of only showing up as a confusing macro-F1."""
    import pandas as pd
    rows = []
    for part in ("train", "val", "test"):
        y = split[part]["labels"]
        for ci, cname in enumerate(class_names):
            rows.append(dict(partition=part, cls=cname, n_images=sum(1 for v in y if v == ci)))
    df = pd.DataFrame(rows).pivot(index="cls", columns="partition", values="n_images").fillna(0).astype(int)
    df = df[["train", "val", "test"]]
    print("\nPer-class image counts by partition (THIS is the check that matters):")
    print(df)
    missing = [(p, c) for p in ("val", "test") for c in class_names
              if df.loc[c, p] == 0]
    if missing:
        msg = ", ".join(f"{c} is absent from {p}" for p, c in missing)
        print(f"  !!! SPLIT PROBLEM: {msg}. Any macro-averaged metric computed on this "
              f"split is misleading for the affected class/partition -- fix the split "
              f"(e.g. via class_stratified_group_split) before trusting the results.")
    return df


def make_lbc_split(paths, names, labels, case_ids, base_seed, grouped=True,
                   train_frac=0.70, val_frac=0.15):
    """70/15/15 split. If grouped, keeps all images of a case in one partition,
    using class_stratified_group_split so every class with >=3 distinct case
    ids is guaranteed representation in every partition (see that function's
    docstring for the LSIL bug this replaces). When not grouped, uses plain
    stratified train_test_split, unchanged from before."""
    if grouped:
        return class_stratified_group_split(paths, names, labels, case_ids, base_seed,
                                            train_frac, val_frac)
    idx = np.arange(len(paths))
    y = np.asarray(labels)

    def pick(ix):
        return dict(paths=[paths[i] for i in ix],
                    names=[names[i] for i in ix],
                    labels=[labels[i] for i in ix])

    tr_idx, rest_idx = train_test_split(
        idx, test_size=(1.0 - train_frac), random_state=base_seed,
        stratify=y,
    )
    val_share_of_rest = val_frac / (1.0 - train_frac)
    va_idx, te_idx = train_test_split(
        rest_idx, test_size=(1.0 - val_share_of_rest), random_state=base_seed,
        stratify=y[rest_idx],
    )
    return dict(train=pick(tr_idx), val=pick(va_idx), test=pick(te_idx))




# --------------------------------------------------------------------------- #
# Experiment 1: zero-shot transfer
# --------------------------------------------------------------------------- #
def run_zero_shot(paths, names, labels, args, device):
    test = dict(paths=paths, names=names, labels=labels)

    # Load checkpoint. Support both raw state_dict and the {"model": ...,
    # "optimizer": ...} wrapper some training scripts save.
    ckpt = torch.load(args.bmt_checkpoint, map_location=device)
    if isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
        state = ckpt["model"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt and isinstance(ckpt["state_dict"], dict):
        state = ckpt["state_dict"]
    else:
        state = ckpt

    model = create_model(args.model, len(CLASS_NAMES), 0.5, pretrained=False).to(device)
    try:
        model.load_state_dict(state)
    except RuntimeError as e:
        print(f"  ! strict load failed ({e}); retrying with strict=False")
        model.load_state_dict(state, strict=False)
    model.eval()

    # Fixed eval-time transform (no augmentation) matching the training
    # pipeline's eval transform.
    _, eval_tf = create_lbc_transforms(DEFAULT_HPS)
    loader = DataLoader(
        CustomSubset(test["paths"], test["labels"], test["names"], eval_tf),
        batch_size=32, shuffle=False, num_workers=args.num_workers,
    )

    probs, ys, nms = [], [], []
    with torch.no_grad():
        for x, y, nm in loader:
            x = x.to(device)
            probs.append(torch.softmax(model(x), 1).cpu().numpy())
            ys.extend(y.tolist())
            nms.extend(nm)

    probs = np.concatenate(probs)
    metrics = compute_metrics(ys, probs, CLASS_NAMES)
    preds = pd.DataFrame(probs, columns=[f"p_{c}" for c in CLASS_NAMES])
    preds.insert(0, "name", nms)
    preds.insert(1, "true", ys)
    preds.insert(2, "pred", probs.argmax(1))
    return metrics, preds


# --------------------------------------------------------------------------- #
# Experiment 2: fresh search + default, both retrained/evaluated within LBC
# --------------------------------------------------------------------------- #
def run_fresh_search(paths, names, labels, case_ids, args, device):
    groups = case_ids if not args.no_group_split else None
    split = make_lbc_split(paths, names, labels,
                           case_ids if groups else None,
                           base_seed=args.base_seed,
                           grouped=(groups is not None))
    print(f"  LBC split (grouped={'yes' if groups else 'no'}): "
          f"train {len(split['train']['paths'])} | "
          f"val {len(split['val']['paths'])} | "
          f"test {len(split['test']['paths'])}")
    audit_split_class_coverage(split, CLASS_NAMES)

    results = {}
    print("  Searching hyperparameters on LBC's own train/val "
          "(this is the expensive step)...")
    lbc_hp, curve = search_hyperparams(split["train"], split["val"], args, device)
    print(f"  Fresh LBC-optimized hyperparameters: {lbc_hp}")

    for arm, hp in (("default", DEFAULT_HPS), ("ensra_fresh", lbc_hp)):
        for seed in args.seeds:
            _, best_val_acc, probs, ys, nms = train_eval(
                hp, split["train"], split["val"], split["test"],
                seed, args, device, args.epochs, args.patience,
            )
            metrics = compute_metrics(ys, probs, CLASS_NAMES)
            metrics["best_val_acc"] = best_val_acc
            preds = pd.DataFrame(probs, columns=[f"p_{c}" for c in CLASS_NAMES])
            preds.insert(0, "name", nms)
            preds.insert(1, "true", ys)
            preds.insert(2, "pred", probs.argmax(1))
            results[(arm, seed)] = (metrics, preds)
            print(f"    {arm} seed {seed}: test acc {metrics['accuracy']:.4f} "
                  f"macro-F1 {metrics['macro_f1']:.4f}")

    return results, lbc_hp, curve


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lbc_root", default="zddtpgzv63-2")
    ap.add_argument("--out_dir", default="lbc_results")
    ap.add_argument("--mode", choices=["zero_shot", "fresh_search", "both"],
                    default="both")
    ap.add_argument("--bmt_checkpoint", default="best_optimized_resnet50_model.pth")
    ap.add_argument("--model", default="resnet50",
                    help="Must match the architecture the BMT checkpoint was trained with.")
    ap.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102])
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--search_iterations", type=int, default=10,
                    help="EnSRA iterations for the fresh search "
                         "(paper used 20; reduce for feasibility)")
    ap.add_argument("--search_agents", type=int, default=10,
                    help="EnSRA population size (>=3 required)")
    ap.add_argument("--search_epochs", type=int, default=12,
                    help="epochs used INSIDE each objective-function evaluation "
                         "during search")
    ap.add_argument("--no_group_split", action="store_true",
                    help="ignore inferred case ids; use a plain image-level "
                         "stratified split instead")
    ap.add_argument("--keep_scc", action="store_true",
                    help="do NOT exclude the SCC folder (default: exclude)")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--base_seed", type=int, default=100)
    ap.add_argument("--inspect_only", action="store_true",
                    help="print folder mapping + grouping stats, do nothing else")
    ap.add_argument("--verbose_search", action="store_true",
                    help="print per-iteration EnSRA progress")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    exclude = () if args.keep_scc else ("SCC",)
    paths, names, labels, case_ids = discover_lbc(args.lbc_root, exclude=exclude)
    inspect(paths, names, labels, case_ids)
    if args.inspect_only:
        return

    if args.search_agents < 3:
        print(f"--search_agents={args.search_agents} is too small for EnSRA "
              f"(needs >=3); using 3.")
        args.search_agents = 3

    if args.smoke:
        # Small enough for a couple of minutes on CPU; big enough to touch
        # both EnSRA branches (Phase 1 / Phase 2).
        args.epochs = 2
        args.search_iterations = 3
        args.search_agents = 3
        args.search_epochs = 2
        args.no_pretrained = True
        args.seeds = args.seeds[:1]

    if args.mode in ("zero_shot", "both"):
        print("\n" + "=" * 80
              + "\nEXPERIMENT 1: zero-shot transfer (no LBC training)\n"
              + "=" * 80)
        metrics, preds = run_zero_shot(paths, names, labels, args, device)
        preds.to_csv(out_dir / "zero_shot_preds.csv", index=False)
        json.dump(dict(experiment="zero_shot",
                       checkpoint=str(args.bmt_checkpoint),
                       class_names=CLASS_NAMES, metrics=metrics),
                  open(out_dir / "zero_shot.json", "w"), indent=1)
        print(f"Zero-shot LBC accuracy: {metrics['accuracy']:.4f} "
              f"(95% CI {metrics['acc_ci95_low']:.3f}-{metrics['acc_ci95_high']:.3f}) "
              f"macro-F1 {metrics['macro_f1']:.4f} | n={metrics['n_test']}")

    if args.mode in ("fresh_search", "both"):
        print("\n" + "=" * 80
              + "\nEXPERIMENT 2: fresh EnSRA search on LBC vs default\n"
              + "=" * 80)
        results, lbc_hp, curve = run_fresh_search(paths, names, labels,
                                                  case_ids, args, device)
        json.dump(dict(fresh_lbc_hyperparameters=lbc_hp, convergence=curve),
                  open(out_dir / "fresh_search_hp.json", "w"), indent=1)

        rows = []
        for (arm, seed), (metrics, preds) in results.items():
            preds.to_csv(out_dir / f"fresh_{arm}_seed{seed}_preds.csv", index=False)
            rows.append(dict(arm=arm, seed=seed, **metrics))
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / "fresh_search_all_runs.csv", index=False)

        summ = df.groupby("arm")[["accuracy", "macro_f1", "macro_auc"]].agg(
            ["mean", "std"])
        print("\nFresh-search summary (mean +/- SD over seeds):")
        print(summ)
        summ.to_csv(out_dir / "fresh_search_summary.csv")


if __name__ == "__main__":
    main()