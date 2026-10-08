#!/usr/bin/env python3
"""
bmt_kfold_cv.py  (fixed)
=======================
Repeated stratified K-fold CV on the BMT dataset, where the EnSRA
hyperparameter search is RE-RUN FRESH on every fold's own train/val split.

Fixes over the previous version:
  * --smoke writes to its own out_dir (kfold_results_smoke) unless --out_dir
    is given explicitly. Previously smoke caches were silently reused by the
    full run, contaminating ~12% of the folds with a 36-image dataset.
  * Every cache file (searched HP, search curve, per-arm result) carries a
    _fingerprint of the run configuration. Caches whose fingerprint does not
    match the current run are ignored and recomputed. This makes stale or
    cross-dataset caches impossible to reuse by accident.
  * EnSRA is warm-started: DEFAULT_HPS is injected as the first search agent.
    The returned HP therefore can never be worse (on the search objective)
    than the default. This removes the failure mode where the search returns
    a degenerate vector and 'searched' loses to 'default' by construction.
  * --search_epochs now defaults to --epochs so the search objective and the
    final training regime match. A warning is printed if they diverge.
  * --fresh wipes out_dir before running.
  * aggregate() groups results by _fingerprint and refuses to pool across
    different run configurations.

RESUME FEATURE:
  If the script crashes or the session dies, DO NOT use --fresh. 
  Simply run the exact same command again. The script will read the 
  _fingerprint of the existing JSON files, skip completed folds, and 
  resume from the last incomplete fold.

Usage
-----
  python bmt_kfold_cv.py --smoke
  python bmt_kfold_cv.py --fresh \
      --data_dir "Brown Multicellular ThinPrep" \
      --n_splits 5 --n_repeats 5 \
      --search_iterations 10 --search_agents 5 \
      --search_epochs 50 --epochs 50
  python bmt_kfold_cv.py --aggregate_only
"""
import argparse
import copy
import json
import math
import os
import random
import shutil
import time
import warnings
from collections import defaultdict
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
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset

warnings.filterwarnings("ignore")

ARMS = ("default", "searched")

# --------------------------------------------------------------------------- #
# Default configuration (used by the "default" arm AND as the EnSRA warm start)
# --------------------------------------------------------------------------- #
DEFAULT_HPS = dict(
    learning_rate=1e-3,
    weight_decay=1e-4,
    batch_size=32,
    dropout_rate=0.5,
    brightness=0.2,
    contrast=0.2,
    rotation=15,
)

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
# Fingerprinting for cache invalidation
# --------------------------------------------------------------------------- #
def base_fingerprint(args, paths, class_names):
    return {
        "data_dir": str(Path(args.data_dir).resolve()),
        "n_images": len(paths),
        "class_names": list(class_names),
        "n_splits": int(args.n_splits),
        "n_repeats": int(args.n_repeats),
        "base_seed": int(args.base_seed),
        "model": str(args.model),
        "no_pretrained": bool(args.no_pretrained),
        "limit_per_class": args.limit_per_class,
    }


def fp_key(fp):
    return json.dumps(fp, sort_keys=True)


def search_fingerprint(base_fp, args):
    d = dict(base_fp)
    d.update({
        "search_iterations": int(args.search_iterations),
        "search_agents": int(args.search_agents),
        "search_epochs": int(args.search_epochs),
        "optimizer": "EnSRA",
    })
    return d


def arm_fingerprint(base_fp, args, arm, hp):
    d = dict(base_fp)
    d.update({
        "arm": arm,
        "epochs": int(args.epochs),
        "patience": int(args.patience),
        "hp": hp,
    })
    return d


# --------------------------------------------------------------------------- #
# EnSRA optimizer
# --------------------------------------------------------------------------- #
def _levy_step(dim):
    """Levy flight random-walk step (used by EnSRA for exploration)."""
    beta = 1.5
    sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) /
             (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = 0.01 * np.random.randn(dim) * sigma
    v = np.random.randn(dim)
    return u / np.power(np.abs(v), 1 / beta)


def EnSRA(objf, dim, lb, ub, Max_iter, n_agents=10, verbose=True,
          initial_positions=None):
    """Enhanced Schrodinger Rat Algorithm with AQSB (adaptive quantum state
    balancing) and QGRP (quantum golden-ratio perturbation) mechanisms.

    Same interface as the previous optimizer: objf is called as objf(*vector),
    and the function returns (best_pos, best_fit, convergence_curve, run_time).
    initial_positions is an optional list of vectors, clamped to bounds and
    injected as the first rows of the initial population (warm start)."""
    PopSize = max(3, int(n_agents))
    if PopSize != n_agents:
        print(f"  ! EnSRA requires >=3 agents; clamping n_agents={n_agents} "
              f"-> {PopSize}")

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

    if initial_positions:
        n_seed = min(len(initial_positions), PopSize)
        for j in range(n_seed):
            pos[j, :] = np.clip(np.asarray(initial_positions[j], dtype=float),
                                lb, ub)
        if verbose:
            print(f"  EnSRA warm-started with {n_seed} seed vector(s)")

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
            # Fall back to the current position for any non-finite component.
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
        if verbose:
            print("Current Iteration + :  ", l + 1)

    run_time = time.time() - start_time

    if not np.isfinite(Best_Cost):
        raise RuntimeError(
            "EnSRA never found a finite objective value. The search budget is "
            "too small, or the objective is returning NaN/inf for every "
            "candidate."
        )
    return Best_X, Best_Cost, convergence_curve, run_time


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


def create_data_transforms(brightness=0.2, contrast=0.2, saturation=0.2,
                           hue=0.1, rotation=15):
    train_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=rotation),
        transforms.ColorJitter(brightness=brightness, contrast=contrast,
                               saturation=saturation, hue=hue),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    return train_transforms, val_transforms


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
# Image discovery
# --------------------------------------------------------------------------- #
def discover_images(data_dir, sort_files=False):
    data_dir = Path(data_dir)
    image_files = [f for f in os.listdir(data_dir)
                   if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    if sort_files:
        image_files = sorted(image_files)
    class_set = set()
    for fn in image_files:
        class_set.add(fn.split("(")[0].strip())
    class_names = sorted(class_set)
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    paths, names, labels = [], [], []
    for fn in image_files:
        cls = fn.split("(")[0].strip()
        paths.append(str(data_dir / fn))
        names.append(fn)
        labels.append(class_to_idx[cls])
    return paths, names, labels, class_names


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


def hp_to_vec(hp):
    return np.array([
        float(hp["learning_rate"]),
        float(hp["weight_decay"]),
        float(BATCH_SIZES.index(int(hp["batch_size"]))),
        float(hp["dropout_rate"]),
        float(hp["brightness"]),
        float(hp["contrast"]),
        float(hp["rotation"]),
    ], dtype=float)


# --------------------------------------------------------------------------- #
# Training + evaluation
# --------------------------------------------------------------------------- #
def train_eval_fold(hp, train, val, test, class_names, model_name, seed,
                    args, device, max_epochs, patience):
    set_seed(seed)
    train_tf, eval_tf = create_data_transforms(
        brightness=hp["brightness"],
        contrast=hp["contrast"],
        saturation=hp["contrast"],
        hue=hp["brightness"] / 2,
        rotation=hp["rotation"],
    )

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

    model = create_model(model_name, len(class_names), hp["dropout_rate"],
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
                np.concatenate(probs) if probs else np.zeros((0, len(class_names))),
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
# Fresh EnSRA search on a single fold, warm-started with DEFAULT_HPS
# --------------------------------------------------------------------------- #
def run_search_for_fold(train, val, class_names, model_name, fold_seed,
                        args, device):
    def objective(*v):
        np_state = np.random.get_state()
        py_state = random.getstate()
        torch_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            hp = vec_to_hp(np.asarray(v, dtype=float))
            _, val_acc, _, _, _ = train_eval_fold(
                hp, train, val, None, class_names, model_name, fold_seed,
                args, device, args.search_epochs, patience=args.search_patience,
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

    # Warm start: default HP is agent 0. The search can therefore never
    # return something worse than the default (on the search objective).
    warm_start = [hp_to_vec(DEFAULT_HPS)]

    pos, fit, curve, run_time = EnSRA(
        objective, PARAM_BOUNDS["dim"], PARAM_BOUNDS["lb"], PARAM_BOUNDS["ub"],
        args.search_iterations,
        n_agents=args.search_agents,
        verbose=args.verbose_search,
        initial_positions=warm_start,
    )
    hp = vec_to_hp(pos)
    hp["best_validation_accuracy"] = 1.0 - fit
    hp["search_wall_minutes"] = run_time / 60.0
    hp["warm_started_with_default"] = True
    return hp, curve.tolist()


# --------------------------------------------------------------------------- #
# K-fold bookkeeping
# --------------------------------------------------------------------------- #
def kfold_indices(labels, n_splits, n_repeats, base_seed):
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                   random_state=base_seed)
    folds = list(rskf.split(np.zeros(len(labels)), labels))
    tagged = []
    for i, (tr_all, te) in enumerate(folds):
        repeat_id, fold_id = divmod(i, n_splits)
        tagged.append((repeat_id, fold_id, tr_all, te))
    return tagged


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def aggregate(out_dir):
    out_dir = Path(out_dir)
    rows, pooled = [], defaultdict(list)

    # Collect per-arm result JSONs and group by fingerprint so that we never
    # pool results from two different run configurations.
    arm_jsons = []
    for jf in sorted(out_dir.glob("r*_f*_*.json")):
        if jf.name.endswith("_searched_hp.json") or jf.name.endswith("_search_curve.json"):
            continue
        arm_jsons.append(jf)

    if not arm_jsons:
        print("Nothing to aggregate yet.")
        return

    fprints = defaultdict(list)
    for jf in arm_jsons:
        try:
            d = json.load(open(jf))
        except Exception:
            continue
        fp = d.get("_fingerprint")
        fprints[fp_key(fp) if fp is not None else "NONE"].append(jf)

    if len(fprints) > 1:
        print("\n!! WARNING: multiple run fingerprints found in", out_dir)
        for k, v in fprints.items():
            print(f"   {len(v)} file(s): {k[:120]}...")
        modal = max(fprints.items(), key=lambda kv: len(kv[1]))[0]
        print(f"   -> aggregating the modal group ({len(fprints[modal])} files); "
              f"others ignored. Delete stale files or use --fresh to clean up.\n")
        keep = set(fprints[modal])
    else:
        keep = set(arm_jsons)

    for jf in sorted(keep):
        d = json.load(open(jf))
        rows.append(dict(arm=d["arm"], repeat=d["repeat"], fold=d["fold"],
                         **d["metrics"]))
        preds_path = out_dir / f"{jf.stem}_preds.csv"
        if preds_path.exists():
            pooled[d["arm"]].append(pd.read_csv(preds_path))

    if not rows:
        print("Nothing to aggregate yet.")
        return

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "all_folds.csv", index=False)

    summ = df.groupby("arm")[["accuracy", "macro_f1", "macro_auc"]].agg(
        ["mean", "std", "count"])
    summ.to_csv(out_dir / "summary_per_fold.csv")

    # Sanity check: n_test should be constant within an arm.
    for arm in df.arm.unique():
        ns = sorted(df[df.arm == arm].n_test.unique().tolist())
        if len(ns) > 1:
            print(f"!! WARNING: arm '{arm}' has mixed n_test values {ns}. "
                  f"This usually means folds from two different datasets "
                  f"(e.g. a leftover smoke run) are being pooled.")

    lines = ["## Repeated stratified K-fold CV (pooled across folds)", "",
             "| Configuration | Folds | Pooled n | Pooled accuracy (%) | 95% CI | Per-fold acc mean +/- SD (%) |",
             "|---|---|---|---|---|---|"]
    for arm in ARMS:
        if not pooled[arm]:
            continue
        allp = pd.concat(pooled[arm], ignore_index=True)
        correct = int((allp.true == allp.pred).sum())
        n = len(allp)
        lo, hi = wilson_ci(correct, n)
        fold_acc = df[df.arm == arm].accuracy
        lines.append(
            f"| {arm} | {df[df.arm == arm].shape[0]} | {n} | {100 * correct / n:.2f} "
            f"| {100 * lo:.1f}-{100 * hi:.1f} "
            f"| {100 * fold_acc.mean():.2f} +/- {100 * fold_acc.std():.2f} |"
        )
    (out_dir / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nSaved to {out_dir}/")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="Brown Multicellular ThinPrep")
    ap.add_argument("--out_dir", default=None,
                    help="Defaults to kfold_results, or kfold_results_smoke "
                         "when --smoke is given.")
    ap.add_argument("--model", default="resnet50")
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    ap.add_argument("--n_splits", type=int, default=5)
    ap.add_argument("--n_repeats", type=int, default=5)
    ap.add_argument("--base_seed", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--sort_files", action="store_true")
    ap.add_argument("--aggregate_only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--limit_per_class", type=int, default=None)
    ap.add_argument("--fresh", action="store_true",
                    help="Delete out_dir contents before running. "
                         "DO NOT USE THIS IF YOU WANT TO RESUME!")

    # Search-specific knobs
    ap.add_argument("--search_iterations", type=int, default=10)
    ap.add_argument("--search_agents", type=int, default=5)
    ap.add_argument("--search_epochs", type=int, default=None,
                    help="Epochs per objective evaluation. Defaults to "
                         "--epochs so the search regime matches the final "
                         "training regime.")
    ap.add_argument("--search_patience", type=int, default=None,
                    help="Early-stopping patience inside the search objective. "
                         "Defaults to --patience.")
    ap.add_argument("--verbose_search", action="store_true")
    args = ap.parse_args()

    # --smoke gets its own output directory unless the user was explicit.
    if args.out_dir is None:
        args.out_dir = "kfold_results_smoke" if args.smoke else "kfold_results"
    out_dir = Path(args.out_dir)

    if args.aggregate_only:
        aggregate(out_dir)
        return

    if args.smoke:
        args.limit_per_class = 12
        args.epochs = 2
        args.no_pretrained = True
        args.n_splits, args.n_repeats, args.num_workers = 3, 1, 0
        args.search_iterations = 3
        args.search_agents = 3
        args.search_epochs = 2
        args.search_patience = 1

    # Defaults that depend on other args.
    if args.search_epochs is None:
        args.search_epochs = args.epochs
    if args.search_patience is None:
        args.search_patience = max(1, args.patience // 3)

    if args.search_epochs < 0.5 * args.epochs:
        print(f"!! WARNING: --search_epochs={args.search_epochs} is much smaller "
              f"than --epochs={args.epochs}. The search will optimise a "
              f"different training regime than the final model, which biases "
              f"it towards small learning rates and weak augmentation.")

    if args.search_agents < 3:
        print(f"--search_agents={args.search_agents} is too small for EnSRA "
              f"(needs >=3); using 3.")
        args.search_agents = 3

    # --- CRITICAL SAFETY WARNING FOR --fresh ---
    if args.fresh and out_dir.exists():
        print("\n" + "="*70)
        print("WARNING: --fresh flag detected. This will DELETE all previous results!")
        print("If you are trying to RESUME a run (e.g., from r4_f1), DO NOT use --fresh.")
        print("="*70 + "\n")
        print(f"--fresh: wiping {out_dir}/")
        shutil.rmtree(out_dir)
    # -------------------------------------------
    
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    paths, names, labels, class_names = discover_images(args.data_dir, args.sort_files)
    if args.limit_per_class:
        keep = []
        for c in range(len(class_names)):
            keep += [i for i, y in enumerate(labels) if y == c][:args.limit_per_class]
        paths = [paths[i] for i in keep]
        names = [names[i] for i in keep]
        labels = [labels[i] for i in keep]

    base_fp = base_fingerprint(args, paths, class_names)
    s_fp = search_fingerprint(base_fp, args)
    print(f"{len(paths)} images | classes {class_names}")
    print(f"out_dir: {out_dir}")

    tagged = kfold_indices(labels, args.n_splits, args.n_repeats, args.base_seed)
    n_arms = len(args.arms)
    total = len(tagged) * n_arms
    done = 0

    y_all = np.asarray(labels)

    for repeat_id, fold_id, tr_all, te in tagged:
        # =====================================================================
        # RESUME FEATURE: 
        # The caching mechanism below automatically checks the _fingerprint of 
        # every JSON file. If it matches the current run configuration, the 
        # fold is skipped entirely. You do NOT need to modify this logic.
        # Just run the script WITHOUT --fresh to resume.
        # =====================================================================
        
        fold_seed = args.base_seed + 1000 * repeat_id + fold_id

        tr_idx, va_idx = train_test_split(
            tr_all, test_size=0.15, random_state=fold_seed,
            stratify=y_all[tr_all],
        )

        def pick(ix):
            return dict(paths=[paths[i] for i in ix],
                        names=[names[i] for i in ix],
                        labels=[labels[i] for i in ix])

        train, val, test = pick(tr_idx), pick(va_idx), pick(te)

        s = [set(d["names"]) for d in (train, val, test)]
        assert not (s[0] & s[1] or s[0] & s[2] or s[1] & s[2]), \
            "train/val/test overlap in fold!"

        # --- Per-fold EnSRA search, with fingerprint-checked cache ---
        searched_hp = None
        if "searched" in args.arms:
            hp_path = out_dir / f"r{repeat_id}_f{fold_id}_searched_hp.json"
            curve_path = out_dir / f"r{repeat_id}_f{fold_id}_search_curve.json"

            cached = None
            if hp_path.exists():
                try:
                    cached = json.load(open(hp_path))
                except Exception:
                    cached = None

            if cached is not None and cached.get("_fingerprint") == s_fp:
                searched_hp = cached["hp"]
                print(f"  [RESUME] Reusing cached searched HP for r{repeat_id}_f{fold_id}")
            else:
                if cached is not None:
                    print(f"  cached HP for r{repeat_id}_f{fold_id} is stale "
                          f"(fingerprint mismatch) -- recomputing")
                print(f"  running fresh EnSRA search on r{repeat_id}_f{fold_id} "
                      f"(agents={args.search_agents}, iters={args.search_iterations}, "
                      f"epochs={args.search_epochs})")
                t0 = time.time()
                searched_hp, curve = run_search_for_fold(
                    train, val, class_names, args.model, fold_seed, args, device,
                )
                json.dump({"_fingerprint": s_fp, "hp": searched_hp},
                          open(hp_path, "w"), indent=1)
                json.dump({"_fingerprint": s_fp, "curve": curve},
                          open(curve_path, "w"), indent=1)
                print(f"  search done in {(time.time() - t0) / 60:.1f} min -> "
                      f"best val acc {searched_hp['best_validation_accuracy']:.4f}")

        # --- Run each requested arm ---
        for arm in args.arms:
            tag = f"r{repeat_id}_f{fold_id}_{arm}"
            out_json = out_dir / f"{tag}.json"
            done += 1

            hp = DEFAULT_HPS if arm == "default" else searched_hp
            if hp is None:
                print(f"[{done}/{total}] {tag}: no HP for arm '{arm}', skipping")
                continue

            a_fp = arm_fingerprint(base_fp, args, arm, hp)

            if out_json.exists():
                try:
                    prev = json.load(open(out_json))
                except Exception:
                    prev = None
                if prev is not None and prev.get("_fingerprint") == a_fp:
                    print(f"[{done}/{total}] {tag}: already done, skipping")
                    continue
                print(f"[{done}/{total}] {tag}: cached result is stale "
                      f"(fingerprint mismatch) -- recomputing")

            print(f"[{done}/{total}] {tag}: training final model "
                  f"(seed={fold_seed}) | HP={hp}")
            t0 = time.time()
            _, best_val_acc, probs, ys, nms = train_eval_fold(
                hp, train, val, test, class_names, args.model, fold_seed,
                args, device, args.epochs, args.patience,
            )
            metrics = compute_metrics(ys, probs, class_names)
            metrics["best_val_acc"] = best_val_acc
            metrics["train_minutes"] = (time.time() - t0) / 60.0

            preds = pd.DataFrame(probs, columns=[f"p_{c}" for c in class_names])
            preds.insert(0, "name", nms)
            preds.insert(1, "true", ys)
            preds.insert(2, "pred", probs.argmax(1))
            preds.to_csv(out_dir / f"{tag}_preds.csv", index=False)

            json.dump({"_fingerprint": a_fp,
                       "arm": arm, "repeat": repeat_id, "fold": fold_id,
                       "seed": fold_seed, "hp": hp,
                       "class_names": class_names, "metrics": metrics},
                      open(out_json, "w"), indent=1)
            print(f"   => acc {metrics['accuracy']:.4f}  "
                  f"macro-F1 {metrics['macro_f1']:.4f}  "
                  f"({metrics['train_minutes']:.1f} min)")

    aggregate(out_dir)


if __name__ == "__main__":
    main()