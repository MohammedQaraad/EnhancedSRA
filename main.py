import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.model_selection import train_test_split
import seaborn as sns
from tqdm import tqdm
import os
from PIL import Image
import random
import warnings
import time
from collections import defaultdict
import json
import math
from copy import deepcopy
import csv
import datetime
from pathlib import Path
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
random_seed = 100
np.random.seed(random_seed)
random.seed(random_seed)
torch.manual_seed(random_seed)
torch.cuda.manual_seed(random_seed)
torch.backends.cudnn.deterministic = True
# Global variables for multiple runs
RUN_CONFIG = {
    'num_runs': 5,
    'results_dir': 'multiple_run_results',
    'current_run': 0
}
# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ===============================
# Enhanced Schrodinger Rat Algorithm (EnSRA)
# ===============================

def levy(dim):
    """Generate Levy flight random-walk step"""
    beta = 1.5
    sigma = (math.gamma(1 + beta) * math.sin(math.pi * beta / 2) /
             (math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = 0.01 * np.random.randn(dim) * sigma
    v = np.random.randn(dim)
    return u / np.power(np.abs(v), 1 / beta)

def EnSRA(objf, dim, lb, ub, Max_iter, PopSize=10):
    """Enhanced Schrodinger Rat Algorithm with AQSB (adaptive quantum state
    balancing) and QGRP (quantum golden-ratio perturbation) mechanisms.

    objf is called as objf(vector). Returns (best_pos, best_fit, convergence_curve)."""
    lb = np.asarray(lb, dtype=float) * np.ones(dim)
    ub = np.asarray(ub, dtype=float) * np.ones(dim)

    # ---------- Initialization ----------
    L = 0.5            # box length parameter
    h = 6.625e-34      # Planck's constant
    phi = 0.618        # golden ratio constant

    Cost = np.full(PopSize, float("inf"))
    pos = np.zeros((PopSize, dim))
    Psai = np.zeros((PopSize, dim))
    quantum_states = np.zeros((PopSize, dim))

    for i in range(dim):
        pos[:, i] = np.random.uniform(0, 1, PopSize) * (ub[i] - lb[i]) + lb[i]

    for i in range(PopSize):
        pos[i, :] = np.clip(pos[i, :], lb, ub)
        Psai[i, :] = math.sqrt(2 / L) * np.sin(pos[i, :]) * np.exp(2)
        Cost[i] = objf(pos[i, :])

    SmellIndex = np.argsort(Cost)
    Best_Cost = Cost[SmellIndex[0]]
    Worst_Cost = Cost[SmellIndex[-1]]
    Best_X = pos[SmellIndex[0], :].copy()
    Best_Psai = Psai[SmellIndex[0], :].copy()
    Worst_Psai = Psai[SmellIndex[-1], :].copy()

    convergence_curve = np.zeros(Max_iter)

    # ---------- Main loop ----------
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
            Z = levy(dim)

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
            Xnew_Cost = objf(Xnew)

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
        print(f"Iteration {l + 1}: Best Fitness = {Best_Cost:.6f}")

    return Best_X, Best_Cost, convergence_curve

# ===============================
# CNN Components
# ===============================

class PapSmearDataset(Dataset):
    def __init__(self, root_dir, transform=None, split='train'):
        self.root_dir = root_dir
        self.transform = transform
        self.split = split
        self.images = []
        self.labels = []
        self.class_names = []
        self.image_names = []
        
        # Get all image files and extract class names from filenames
        image_files = [f for f in os.listdir(root_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        # Extract unique class names from filenames
        class_set = set()
        for filename in image_files:
            class_name = filename.split('(')[0]
            class_set.add(class_name)
        
        self.class_names = sorted(list(class_set))
        self.class_to_idx = {class_name: idx for idx, class_name in enumerate(self.class_names)}
        
        # Prepare image paths and labels
        for filename in image_files:
            class_name = filename.split('(')[0]
            self.images.append(os.path.join(root_dir, filename))
            self.labels.append(self.class_to_idx[class_name])
            self.image_names.append(filename)
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image_path = self.images[idx]
        image = Image.open(image_path).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label, self.image_names[idx]

class CustomSubset(Dataset):
    def __init__(self, image_paths, labels, image_names, class_names, class_to_idx, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.image_names = image_names
        self.class_names = class_names
        self.class_to_idx = class_to_idx
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert('RGB')
        label = self.labels[idx]
        image_name = self.image_names[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label, image_name

def create_data_transforms(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, rotation=15):
    """Create data transforms with configurable parameters"""
    train_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=rotation),
        transforms.ColorJitter(brightness=brightness, contrast=contrast, 
                              saturation=saturation, hue=hue),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transforms, val_transforms

def create_model(model_name, num_classes, dropout_rate=0.5, pretrained=True):
    """Create and modify pre-trained models with configurable dropout"""
    if model_name == 'resnet50':
        model = models.resnet50(pretrained=pretrained)
        model.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(model.fc.in_features, num_classes)
        )
    elif model_name == 'densenet121':
        model = models.densenet121(pretrained=pretrained)
        model.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(model.classifier.in_features, num_classes)
        )
    elif model_name == 'efficientnet_b0':
        model = models.efficientnet_b0(pretrained=pretrained)
        model.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(model.classifier[1].in_features, num_classes)
        )
    else:
        raise ValueError(f"Model {model_name} not supported in optimization")
    
    return model

def train_model_optimized(model, train_loader, val_loader, params, num_classes, max_epochs=20):
    """Train model with optimized parameters - reduced epochs for faster optimization"""
    model = model.to(device)
    
    # Unpack parameters
    learning_rate, weight_decay, batch_size_factor, dropout_rate = params
    
    # Create optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.7, patience=3)
    
    best_val_acc = 0.0
    patience = 5
    patience_counter = 0
    
    for epoch in range(max_epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        running_corrects = 0
        total_samples = 0
        
        for inputs, labels, _ in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
            total_samples += inputs.size(0)
        
        # Validation phase
        model.eval()
        val_running_corrects = 0
        val_total_samples = 0
        val_running_loss = 0.0
        
        with torch.no_grad():
            for inputs, labels, _ in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)
                
                val_running_loss += loss.item() * inputs.size(0)
                val_running_corrects += torch.sum(preds == labels.data)
                val_total_samples += inputs.size(0)
        
        epoch_val_loss = val_running_loss / val_total_samples
        epoch_val_acc = val_running_corrects.double() / val_total_samples
        
        scheduler.step(epoch_val_loss)
        
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            break
    
    return best_val_acc.item()

# Global variables for optimization
global_train_loader = None
global_val_loader = None
global_model_name = None
global_num_classes = None
global_dataset_info = None

def objective_function(params):
    """Objective function for EnSRA optimization"""
    try:
        # Unpack parameters
        learning_rate = params[0]  # 0.0001 to 0.01
        weight_decay = params[1]   # 1e-6 to 1e-2
        batch_size_factor = int(params[2])  # 16, 32, 64 -> will be mapped
        dropout_rate = params[3]   # 0.1 to 0.7
        brightness = params[4]     # 0.1 to 0.3
        contrast = params[5]       # 0.1 to 0.3
        rotation = int(params[6])  # 5 to 25
        
        # Map batch_size_factor to actual batch size
        batch_sizes = [16, 32, 64]
        batch_size = batch_sizes[min(max(0, batch_size_factor), 2)]
        
        # Create transforms with optimized parameters
        train_transforms, val_transforms = create_data_transforms(
            brightness=brightness, contrast=contrast, 
            saturation=contrast, hue=brightness/2, rotation=rotation
        )
        
        # Recreate datasets with new transforms
        train_dataset = CustomSubset(
            global_dataset_info['X_train'], global_dataset_info['y_train'], 
            global_dataset_info['train_names'], global_dataset_info['class_names'], 
            global_dataset_info['class_to_idx'], train_transforms
        )
        val_dataset = CustomSubset(
            global_dataset_info['X_val'], global_dataset_info['y_val'], 
            global_dataset_info['val_names'], global_dataset_info['class_names'], 
            global_dataset_info['class_to_idx'], val_transforms
        )
        
        # Create data loaders with optimized batch size
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
        
        # Create model with optimized dropout
        model = create_model(global_model_name, global_num_classes, dropout_rate)
        
        # Train and evaluate
        val_accuracy = train_model_optimized(model, train_loader, val_loader, 
                                           [learning_rate, weight_decay, batch_size_factor, dropout_rate], 
                                           global_num_classes)
        
        # Return negative accuracy for minimization
        fitness = 1.0 - val_accuracy
        
        print(f"Params: LR={learning_rate:.6f}, WD={weight_decay:.6f}, BS={batch_size}, "
              f"DO={dropout_rate:.3f}, BR={brightness:.3f}, ROT={rotation} -> "
              f"Val_Acc={val_accuracy:.4f}, Fitness={fitness:.6f}")
        
        return fitness
        
    except Exception as e:
        print(f"Error in objective function: {str(e)}")
        return 1.0  # Return worst possible fitness

def optimize_hyperparameters(model_name, dataset_info, num_classes, max_iterations=20):
    """Optimize hyperparameters using EnSRA"""
    global global_train_loader, global_val_loader, global_model_name, global_num_classes, global_dataset_info
    
    global_model_name = model_name
    global_num_classes = num_classes
    global_dataset_info = dataset_info
    
    # Define parameter bounds
    # [learning_rate, weight_decay, batch_size_factor, dropout_rate, brightness, contrast, rotation]
    lb = [0.0001, 1e-6, 0, 0.1, 0.1, 0.1, 5]
    ub = [0.01,   1e-2, 2, 0.7, 0.3, 0.3, 25]
    dim = 7
    
    print(f"\n{'='*80}")
    print(f"OPTIMIZING HYPERPARAMETERS FOR {model_name.upper()}")
    print(f"{'='*80}")
    print("Parameter ranges:")
    print(f"Learning Rate: {lb[0]} - {ub[0]}")
    print(f"Weight Decay: {lb[1]} - {ub[1]}")
    print(f"Batch Size: 16, 32, 64")
    print(f"Dropout Rate: {lb[3]} - {ub[3]}")
    print(f"Brightness: {lb[4]} - {ub[4]}")
    print(f"Contrast: {lb[5]} - {ub[5]}")
    print(f"Rotation: {lb[6]} - {ub[6]}")
    print(f"{'='*80}")
    
    # Run EnSRA optimization
    best_params, best_fitness, convergence = EnSRA(objective_function, dim, lb, ub, max_iterations)
    
    # Convert back to interpretable parameters
    batch_sizes = [16, 32, 64]
    optimized_params = {
        'learning_rate': best_params[0],
        'weight_decay': best_params[1],
        'batch_size': batch_sizes[min(max(0, int(best_params[2])), 2)],
        'dropout_rate': best_params[3],
        'brightness': best_params[4],
        'contrast': best_params[5],
        'rotation': int(best_params[6]),
        'best_validation_accuracy': 1.0 - best_fitness
    }
    
    return optimized_params, convergence

def train_final_model(model_name, dataset_info, optimized_params, num_epochs=50):
    """Train final model with optimized parameters"""
    print(f"\n{'='*60}")
    print(f"TRAINING FINAL {model_name.upper()} MODEL WITH OPTIMIZED PARAMETERS")
    print(f"{'='*60}")
    
    # Create optimized transforms
    train_transforms, val_transforms = create_data_transforms(
        brightness=optimized_params['brightness'],
        contrast=optimized_params['contrast'],
        saturation=optimized_params['contrast'],
        hue=optimized_params['brightness']/2,
        rotation=optimized_params['rotation']
    )
    
    # Create datasets
    train_dataset = CustomSubset(
        dataset_info['X_train'], dataset_info['y_train'], 
        dataset_info['train_names'], dataset_info['class_names'], 
        dataset_info['class_to_idx'], train_transforms
    )
    val_dataset = CustomSubset(
        dataset_info['X_val'], dataset_info['y_val'], 
        dataset_info['val_names'], dataset_info['class_names'], 
        dataset_info['class_to_idx'], val_transforms
    )
    test_dataset = CustomSubset(
        dataset_info['X_test'], dataset_info['y_test'], 
        dataset_info['test_names'], dataset_info['class_names'], 
        dataset_info['class_to_idx'], val_transforms
    )
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=optimized_params['batch_size'], 
                             shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=optimized_params['batch_size'], 
                           shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=optimized_params['batch_size'], 
                            shuffle=False, num_workers=4)
    
    # Create optimized model
    model = create_model(model_name, len(dataset_info['class_names']), 
                        optimized_params['dropout_rate'])
    model = model.to(device)
    
    # Setup training components
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), 
                          lr=optimized_params['learning_rate'], 
                          weight_decay=optimized_params['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # Training loop
    history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    best_val_acc = 0.0
    best_model_state = None
    patience = 10
    patience_counter = 0
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        running_corrects = 0
        total_samples = 0
        
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]')
        for inputs, labels, _ in train_pbar:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == labels.data)
            total_samples += inputs.size(0)
            
            train_pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{running_corrects.double() / total_samples:.4f}'
            })
        
        epoch_train_loss = running_loss / total_samples
        epoch_train_acc = running_corrects.double() / total_samples
        
        # Validation phase
        model.eval()
        val_running_loss = 0.0
        val_running_corrects = 0
        val_total_samples = 0
        
        with torch.no_grad():
            for inputs, labels, _ in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                loss = criterion(outputs, labels)
                
                val_running_loss += loss.item() * inputs.size(0)
                val_running_corrects += torch.sum(preds == labels.data)
                val_total_samples += inputs.size(0)
        
        epoch_val_loss = val_running_loss / val_total_samples
        epoch_val_acc = val_running_corrects.double() / val_total_samples
        
        scheduler.step(epoch_val_loss)
        
        # Save history
        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc.item())
        history['val_loss'].append(epoch_val_loss)
        history['val_acc'].append(epoch_val_acc.item())
        
        print(f'Epoch {epoch+1:2d}: Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc:.4f} | '
              f'Val Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc:.4f}')
        
        # Early stopping and best model saving
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            best_model_state = model.state_dict().copy()
            patience_counter = 0
            torch.save(best_model_state, f'best_optimized_{model_name}_model.pth')
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            print(f'Early stopping triggered after {epoch+1} epochs')
            break
    
    # Load best model and evaluate on test set
    model.load_state_dict(best_model_state)
    model.eval()
    
    test_running_corrects = 0
    test_total_samples = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels, _ in tqdm(test_loader, desc='Testing'):
            inputs = inputs.to(device)
            labels = labels.to(device)  # Move labels to GPU
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            test_running_corrects += torch.sum(preds == labels.data)
            test_total_samples += inputs.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())  # Move to CPU for storage
    
    test_accuracy = test_running_corrects.double() / test_total_samples
    
    print(f'\nFinal Results for Optimized {model_name.upper()}:')
    print(f'Best Validation Accuracy: {best_val_acc:.4f}')
    print(f'Test Accuracy: {test_accuracy:.4f}')
    
    return model, history, test_accuracy.item(), all_labels, all_preds
    #return model, history, test_accuracy.item(), all_labels, all_preds

def plot_optimization_convergence(convergence_curves, model_names):
    """Plot optimization convergence curves"""
    plt.figure(figsize=(12, 8))
    
    for model_name, convergence in zip(model_names, convergence_curves):
        # Convert fitness back to accuracy for plotting
        accuracy_curve = 1.0 - convergence
        plt.plot(accuracy_curve, label=f'{model_name.upper()}', linewidth=2, marker='o', markersize=4)
    
    plt.xlabel('Iteration', fontsize=12, fontweight='bold')
    plt.ylabel('Best Validation Accuracy', fontsize=12, fontweight='bold')
    plt.title('EnSRA Optimization Convergence', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('ensra_optimization_convergence.png', dpi=300, bbox_inches='tight')
    plt.show()


def create_comprehensive_analysis(all_optimization_results, all_final_results, class_names, model_names):
    """Create comprehensive analysis across all runs"""
    results_dir = Path(RUN_CONFIG['results_dir'])
    
    # Collect all results
    all_summaries = []
    
    for run_id, run_results in all_final_results.items():
        for model_name, model_results in run_results.items():
            if model_name in all_optimization_results[run_id]:
                summary = {
                    'run_id': run_id + 1,
                    'model': model_name.upper(),
                    'test_accuracy': model_results['test_accuracy'],
                    'final_train_accuracy': model_results['history']['train_acc'][-1],
                    'final_val_accuracy': model_results['history']['val_acc'][-1],
                    'best_val_accuracy': max(model_results['history']['val_acc']),
                    'total_epochs': len(model_results['history']['train_loss']),
                    'learning_rate': all_optimization_results[run_id][model_name]['learning_rate'],
                    'weight_decay': all_optimization_results[run_id][model_name]['weight_decay'],
                    'batch_size': all_optimization_results[run_id][model_name]['batch_size'],
                    'dropout_rate': all_optimization_results[run_id][model_name]['dropout_rate']
                }
                all_summaries.append(summary)
    
    # Create comprehensive DataFrame
    summary_df = pd.DataFrame(all_summaries)
    
    # Save comprehensive results
    summary_df.to_csv(results_dir / "all_runs_comprehensive_results.csv", index=False)
    
    # Create summary statistics
    stats_df = summary_df.groupby('model').agg({
        'test_accuracy': ['mean', 'std', 'min', 'max'],
        'final_val_accuracy': ['mean', 'std'],
        'total_epochs': ['mean', 'std'],
        'learning_rate': ['mean', 'std'],
        'weight_decay': ['mean', 'std']
    }).round(4)
    
    stats_df.to_csv(results_dir / "summary_statistics.csv")
    
    # Create visualization of results across runs
    plt.figure(figsize=(12, 8))
    
    for model in summary_df['model'].unique():
        model_data = summary_df[summary_df['model'] == model]
        plt.plot(model_data['run_id'], model_data['test_accuracy'], 
                marker='o', linewidth=2, markersize=8, label=model)
    
    plt.xlabel('Run Number', fontsize=12, fontweight='bold')
    plt.ylabel('Test Accuracy', fontsize=12, fontweight='bold')
    plt.title('Test Accuracy Across Multiple Runs', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(range(1, RUN_CONFIG['num_runs'] + 1))
    plt.tight_layout()
    plt.savefig(results_dir / "accuracy_across_runs.png", dpi=300, bbox_inches='tight')
    plt.close()
    
    # Print summary
    print(f"\n{'='*80}")
    print("COMPREHENSIVE RESULTS SUMMARY")
    print(f"{'='*80}")
    print(f"Total runs completed: {RUN_CONFIG['num_runs']}")
    
    for model in model_names:
        model_data = summary_df[summary_df['model'] == model.upper()]
        if len(model_data) > 0:
            mean_acc = model_data['test_accuracy'].mean()
            std_acc = model_data['test_accuracy'].std()
            print(f"{model.upper()}: {mean_acc:.4f} ± {std_acc:.4f} "
                  f"(range: {model_data['test_accuracy'].min():.4f}-{model_data['test_accuracy'].max():.4f})")



def main():
    """Main function for EnSRA-optimized CNN training with multiple runs"""
    # Create results directory
    results_dir = Path(RUN_CONFIG['results_dir'])
    results_dir.mkdir(exist_ok=True)
    
    # Dataset directory
    directory = "Brown Multicellular ThinPrep"
    
    if not os.path.exists(directory):
        print(f"Error: Directory '{directory}' not found!")
        return
    
    # Create dataset
    dataset = PapSmearDataset(directory)
    print(f"Total images: {len(dataset)}")
    print(f"Classes: {dataset.class_names}")
    
    if len(dataset) == 0:
        print("Error: No images found!")
        return
    
    # Prepare data for splitting
    X = dataset.images
    y = dataset.labels
    image_names = dataset.image_names
    
    # Storage for all runs
    all_optimization_results = {}
    all_final_results = {}
    
    # Perform multiple runs
    for run_id in range(RUN_CONFIG['num_runs']):
        RUN_CONFIG['current_run'] = run_id
        print(f"\n{'='*100}")
        print(f"STARTING RUN {run_id + 1}/{RUN_CONFIG['num_runs']}")
        print(f"{'='*100}")
        
        # Set different random seed for each run
        current_seed = random_seed + run_id
        torch.manual_seed(current_seed)
        np.random.seed(current_seed)
        random.seed(current_seed)
        
        # Split dataset with current seed
        X_train, X_temp, y_train, y_temp, train_names, temp_names = train_test_split(
            X, y, image_names, 
            test_size=0.3, random_state=current_seed, stratify=y
        )
        
        X_val, X_test, y_val, y_test, val_names, test_names = train_test_split(
            X_temp, y_temp, temp_names, 
            test_size=0.5, random_state=current_seed, stratify=y_temp
        )
        
        # Create dataset info dictionary
        dataset_info = {
            'X_train': X_train, 'y_train': y_train, 'train_names': train_names,
            'X_val': X_val, 'y_val': y_val, 'val_names': val_names,
            'X_test': X_test, 'y_test': y_test, 'test_names': test_names,
            'class_names': dataset.class_names,
            'class_to_idx': dataset.class_to_idx
        }
        
        print(f"Run {run_id+1} - Training samples: {len(X_train)}")
        print(f"Run {run_id+1} - Validation samples: {len(X_val)}")
        print(f"Run {run_id+1} - Test samples: {len(X_test)}")
        
        # Models to optimize
        models_to_optimize = ['resnet50']
        
        # Storage for current run results
        run_optimization_results = {}
        run_final_results = {}
        
        # Optimize each model
        for model_name in models_to_optimize:
            print(f"\n{'#'*100}")
            print(f"RUN {run_id+1} - PROCESSING MODEL: {model_name.upper()}")
            print(f"{'#'*100}")
            
            try:
                # Step 1: Optimize hyperparameters - FIXED PARAMETER NAME
                optimized_params, convergence = optimize_hyperparameters(
                    model_name, dataset_info, len(dataset.class_names), max_iterations=20
                )
                
                # Step 2: Train final model
                final_model, history, test_accuracy, test_labels, test_preds = train_final_model(
                    model_name, dataset_info, optimized_params, num_epochs=30
                )
                
                # Store results for this run
                run_optimization_results[model_name] = optimized_params
                run_final_results[model_name] = {
                    'history': history,
                    'test_accuracy': test_accuracy,
                    'test_labels': test_labels,
                    'test_preds': test_preds,
                    'model': final_model
                }
                
                # Save run-specific results
                save_run_results(run_id, model_name, optimized_params, history, 
                               test_accuracy, test_labels, test_preds, dataset.class_names)
                
            except Exception as e:
                print(f"Error in run {run_id+1} for {model_name}: {str(e)}")
                import traceback
                traceback.print_exc()
                continue
        
        # Store run results
        all_optimization_results[run_id] = run_optimization_results
        all_final_results[run_id] = run_final_results
    
    # Create comprehensive analysis across all runs
    if all_final_results:
        create_comprehensive_analysis(all_optimization_results, all_final_results, 
                                    dataset.class_names, models_to_optimize)
        
        print(f"\n{'='*100}")
        print("ALL RUNS COMPLETED SUCCESSFULLY!")
        print(f"{'='*100}")
        print(f"Results saved in: {results_dir}/")

def save_run_results(run_id, model_name, optimized_params, history, test_accuracy, 
                    test_labels, test_preds, class_names):
    """Save results for a single run"""
    results_dir = Path(RUN_CONFIG['results_dir'])
    run_dir = results_dir / f"run_{run_id+1}"
    run_dir.mkdir(exist_ok=True)
    
    # 1. Save optimization parameters
    params_file = run_dir / f"{model_name}_optimized_params.json"
    with open(params_file, 'w') as f:
        json.dump(optimized_params, f, indent=4)
    
    # 2. Save training history to CSV
    history_file = run_dir / f"{model_name}_training_history.csv"
    history_df = pd.DataFrame(history)
    history_df['epoch'] = range(1, len(history_df) + 1)
    
    # Reorder columns to have epoch first
    cols = ['epoch'] + [col for col in history_df.columns if col != 'epoch']
    history_df = history_df[cols]
    history_df.to_csv(history_file, index=False)
    
    # 3. Save test predictions and metrics
    test_results_file = run_dir / f"{model_name}_test_results.csv"
    test_results = {
        'true_label': test_labels,
        'predicted_label': test_preds,
        'true_class': [class_names[label] for label in test_labels],
        'predicted_class': [class_names[pred] for pred in test_preds],
        'correct': [1 if true == pred else 0 for true, pred in zip(test_labels, test_preds)]
    }
    test_df = pd.DataFrame(test_results)
    test_df.to_csv(test_results_file, index=False)
    
    # 4. Save classification report
    report = classification_report(test_labels, test_preds, target_names=class_names, output_dict=True)
    report_file = run_dir / f"{model_name}_classification_report.json"
    with open(report_file, 'w') as f:
        json.dump(report, f, indent=4)
    
    # 5. Save detailed metrics per class
    metrics_file = run_dir / f"{model_name}_detailed_metrics.csv"
    metrics_data = []
    for class_name in class_names:
        if class_name in report:
            metrics_data.append({
                'class': class_name,
                'precision': report[class_name]['precision'],
                'recall': report[class_name]['recall'],
                'f1_score': report[class_name]['f1-score'],
                'support': report[class_name]['support']
            })
    
    # Add overall metrics
    metrics_data.append({
        'class': 'macro_avg',
        'precision': report['macro avg']['precision'],
        'recall': report['macro avg']['recall'],
        'f1_score': report['macro avg']['f1-score'],
        'support': report['macro avg']['support']
    })
    
    metrics_data.append({
        'class': 'weighted_avg',
        'precision': report['weighted avg']['precision'],
        'recall': report['weighted avg']['recall'],
        'f1_score': report['weighted avg']['f1-score'],
        'support': report['weighted avg']['support']
    })
    
    metrics_data.append({
        'class': 'overall_accuracy',
        'precision': report['accuracy'],
        'recall': report['accuracy'],
        'f1_score': report['accuracy'],
        'support': sum(report[class_names[0]]['support'] for class_name in class_names)
    })
    
    metrics_df = pd.DataFrame(metrics_data)
    metrics_df.to_csv(metrics_file, index=False)
    
    # 6. Save run summary
    summary_file = run_dir / f"{model_name}_run_summary.json"
    summary = {
        'run_id': run_id + 1,
        'model': model_name,
        'test_accuracy': test_accuracy,
        'optimized_parameters': optimized_params,
        'total_epochs_trained': len(history['train_loss']),
        'final_train_accuracy': history['train_acc'][-1],
        'final_val_accuracy': history['val_acc'][-1],
        'best_train_accuracy': max(history['train_acc']),
        'best_val_accuracy': max(history['val_acc']),
        'final_train_loss': history['train_loss'][-1],
        'final_val_loss': history['val_loss'][-1],
        'best_train_loss': min(history['train_loss']),
        'best_val_loss': min(history['val_loss']),
        'training_history_columns': list(history.keys()),
        'timestamp': datetime.datetime.now().isoformat(),
        'class_names': class_names,
        'test_set_size': len(test_labels),
        'correct_predictions': sum(1 for true, pred in zip(test_labels, test_preds) if true == pred),
        'incorrect_predictions': sum(1 for true, pred in zip(test_labels, test_preds) if true != pred)
    }
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=4)
    
    # 7. Save epoch-by-epoch learning rate (if available)
    # This would need to be captured during training, but we'll create a placeholder
    lr_history_file = run_dir / f"{model_name}_learning_history.csv"
    lr_data = {
        'epoch': range(1, len(history['train_loss']) + 1),
        'train_loss': history['train_loss'],
        'val_loss': history['val_loss'],
        'train_accuracy': history['train_acc'],
        'val_accuracy': history['val_acc'],
        'learning_rate': [optimized_params['learning_rate']] * len(history['train_loss'])  # Placeholder
    }
    lr_df = pd.DataFrame(lr_data)
    lr_df.to_csv(lr_history_file, index=False)
    
    # 8. Save training curves
    plot_training_curves(history, model_name, run_id, class_names)
    
    # 9. Save confusion matrix
    plot_confusion_matrix_for_run(test_labels, test_preds, class_names, model_name, run_id)
    
    # 10. Save parameter evolution during optimization (if available)
    # This would need to be captured during EnSRA optimization
    param_evolution_file = run_dir / f"{model_name}_parameter_evolution.csv"
    param_data = {
        'parameter': list(optimized_params.keys()),
        'optimized_value': list(optimized_params.values()),
        'parameter_type': [type(val).__name__ for val in optimized_params.values()]
    }
    param_df = pd.DataFrame(param_data)
    param_df.to_csv(param_evolution_file, index=False)
    
    # 11. Create a comprehensive results summary CSV
    comprehensive_file = run_dir / f"{model_name}_comprehensive_results.csv"
    comprehensive_data = [{
        'run_id': run_id + 1,
        'model': model_name,
        'test_accuracy': test_accuracy,
        'test_accuracy_percentage': f"{test_accuracy * 100:.2f}%",
        'learning_rate': optimized_params['learning_rate'],
        'weight_decay': optimized_params['weight_decay'],
        'batch_size': optimized_params['batch_size'],
        'dropout_rate': optimized_params['dropout_rate'],
        'brightness': optimized_params['brightness'],
        'contrast': optimized_params['contrast'],
        'rotation': optimized_params['rotation'],
        'total_epochs': len(history['train_loss']),
        'final_train_acc': history['train_acc'][-1],
        'final_val_acc': history['val_acc'][-1],
        'best_val_acc': max(history['val_acc']),
        'final_train_loss': history['train_loss'][-1],
        'final_val_loss': history['val_loss'][-1],
        'macro_avg_f1': report['macro avg']['f1-score'],
        'weighted_avg_f1': report['weighted avg']['f1-score'],
        'correct_predictions': sum(1 for true, pred in zip(test_labels, test_preds) if true == pred),
        'total_predictions': len(test_labels),
        'success_rate': f"{(sum(1 for true, pred in zip(test_labels, test_preds) if true == pred) / len(test_labels)) * 100:.2f}%"
    }]
    
    comprehensive_df = pd.DataFrame(comprehensive_data)
    comprehensive_df.to_csv(comprehensive_file, index=False)
    
    # 12. Save per-class performance metrics as CSV
    class_performance_file = run_dir / f"{model_name}_class_performance.csv"
    class_performance_data = []
    for i, class_name in enumerate(class_names):
        class_mask = [True if label == i else False for label in test_labels]
        class_preds = [pred for pred, mask in zip(test_preds, class_mask) if mask]
        class_labels = [label for label, mask in zip(test_labels, class_mask) if mask]
        
        if len(class_labels) > 0:
            class_accuracy = accuracy_score(class_labels, class_preds)
            class_precision = report[class_name]['precision']
            class_recall = report[class_name]['recall']
            class_f1 = report[class_name]['f1-score']
            class_support = report[class_name]['support']
            
            class_performance_data.append({
                'class_name': class_name,
                'class_id': i,
                'accuracy': class_accuracy,
                'precision': class_precision,
                'recall': class_recall,
                'f1_score': class_f1,
                'support': class_support,
                'correct_predictions': sum(1 for true, pred in zip(class_labels, class_preds) if true == pred),
                'incorrect_predictions': sum(1 for true, pred in zip(class_labels, class_preds) if true != pred)
            })
    
    class_performance_df = pd.DataFrame(class_performance_data)
    class_performance_df.to_csv(class_performance_file, index=False)
    
    print(f"Run {run_id+1} - {model_name.upper()} results saved in: {run_dir}")
    print(f"  - Test Accuracy: {test_accuracy:.4f} ({test_accuracy * 100:.2f}%)")
    print(f"  - Training History: {len(history['train_loss'])} epochs")
    print(f"  - Best Val Accuracy: {max(history['val_acc']):.4f}")
    print(f"  - Files generated: 12 different CSV/JSON/PNG files")
    


def plot_training_curves(history, model_name, run_id, class_names):
    """Plot and save training curves for a single run"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss curves
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    axes[0, 0].set_title(f'Run {run_id+1} - {model_name.upper()} - Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy curves
    axes[0, 1].plot(epochs, history['train_acc'], 'b-', label='Training Accuracy', linewidth=2)
    axes[0, 1].plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy', linewidth=2)
    axes[0, 1].set_title(f'Run {run_id+1} - {model_name.upper()} - Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Learning curves (train vs val accuracy)
    axes[1, 0].plot(epochs, history['train_acc'], 'b-', label='Training', linewidth=2)
    axes[1, 0].plot(epochs, history['val_acc'], 'r-', label='Validation', linewidth=2)
    axes[1, 0].set_title(f'Run {run_id+1} - {model_name.upper()} - Learning Curves')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Accuracy')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # For confusion matrix, we'll leave it empty since we don't have test data here
    axes[1, 1].text(0.5, 0.5, 'Confusion Matrix\n(see separate file)', 
                   ha='center', va='center', transform=axes[1, 1].transAxes, fontsize=12)
    axes[1, 1].set_title(f'Run {run_id+1} - Confusion Matrix')
    axes[1, 1].set_xticks([])
    axes[1, 1].set_yticks([])
    
    plt.tight_layout()
    
    # Save figure
    results_dir = Path(RUN_CONFIG['results_dir'])
    run_dir = results_dir / f"run_{run_id+1}"
    plt.savefig(run_dir / f"{model_name}_training_curves.png", dpi=300, bbox_inches='tight')
    plt.close()


def plot_confusion_matrix_for_run(test_labels, test_preds, class_names, model_name, run_id):
    """Plot and save confusion matrix for a run"""
    plt.figure(figsize=(8, 6))
    cm = confusion_matrix(test_labels, test_preds)
    
    # Create heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Number of Samples'})
    
    plt.title(f'Run {run_id+1} - {model_name.upper()} - Confusion Matrix\nTest Accuracy: {accuracy_score(test_labels, test_preds):.4f}', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
    plt.ylabel('True Label', fontsize=12, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    # Calculate and display additional metrics
    total_samples = np.sum(cm)
    correct_predictions = np.trace(cm)
    overall_accuracy = correct_predictions / total_samples
    
    # Add text box with metrics
    textstr = f'Overall Accuracy: {overall_accuracy:.4f}\nCorrect: {correct_predictions}/{total_samples}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
    plt.text(0.95, 0.95, textstr, transform=plt.gca().transAxes, fontsize=10,
             verticalalignment='top', horizontalalignment='right', bbox=props)
    
    plt.tight_layout()
    
    # Save figure
    results_dir = Path(RUN_CONFIG['results_dir'])
    run_dir = results_dir / f"run_{run_id+1}"
    plt.savefig(run_dir / f"{model_name}_confusion_matrix.png", dpi=300, bbox_inches='tight')
    plt.close()
    
def plot_final_training_histories(histories, model_names):
    """Plot training histories for optimized models"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Training Loss
    axes[0, 0].set_title('Optimized Models - Training Loss', fontsize=14, fontweight='bold')
    for model_name in model_names:
        if model_name in histories:
            axes[0, 0].plot(histories[model_name]['train_loss'], 
                          label=f'{model_name.upper()}', linewidth=2)
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Validation Loss
    axes[0, 1].set_title('Optimized Models - Validation Loss', fontsize=14, fontweight='bold')
    for model_name in model_names:
        if model_name in histories:
            axes[0, 1].plot(histories[model_name]['val_loss'], 
                          label=f'{model_name.upper()}', linewidth=2)
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Training Accuracy
    axes[1, 0].set_title('Optimized Models - Training Accuracy', fontsize=14, fontweight='bold')
    for model_name in model_names:
        if model_name in histories:
            axes[1, 0].plot(histories[model_name]['train_acc'], 
                          label=f'{model_name.upper()}', linewidth=2)
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Accuracy')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Validation Accuracy
    axes[1, 1].set_title('Optimized Models - Validation Accuracy', fontsize=14, fontweight='bold')
    for model_name in model_names:
        if model_name in histories:
            axes[1, 1].plot(histories[model_name]['val_acc'], 
                          label=f'{model_name.upper()}', linewidth=2)
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('final_training_histories.png', dpi=300, bbox_inches='tight')
    plt.show()



def create_optimization_summary(optimization_results, test_accuracies, model_names, 
                              class_names, all_labels_dict, all_preds_dict):
    """Create comprehensive optimization summary"""
    summary_data = []
    
    for model_name in model_names:
        if model_name in optimization_results and model_name in test_accuracies:
            # Get optimization results
            params = optimization_results[model_name]
            test_acc = test_accuracies[model_name]
            
            # Calculate classification metrics
            report = classification_report(all_labels_dict[model_name], 
                                         all_preds_dict[model_name], 
                                         target_names=class_names, 
                                         output_dict=True)
            
            row_data = {
                'Model': model_name.upper(),
                'Test_Accuracy': f"{test_acc:.4f} ({test_acc*100:.2f}%)",
                'Optimized_Learning_Rate': f"{params['learning_rate']:.6f}",
                'Optimized_Weight_Decay': f"{params['weight_decay']:.6f}",
                'Optimized_Batch_Size': params['batch_size'],
                'Optimized_Dropout_Rate': f"{params['dropout_rate']:.3f}",
                'Optimized_Brightness': f"{params['brightness']:.3f}",
                'Optimized_Contrast': f"{params['contrast']:.3f}",
                'Optimized_Rotation': params['rotation'],
                'Validation_Accuracy_During_Optimization': f"{params['best_validation_accuracy']:.4f}",
                'Macro_Avg_F1': f"{report['macro avg']['f1-score']:.4f}",
                'Weighted_Avg_F1': f"{report['weighted avg']['f1-score']:.4f}"
            }
            
            # Add per-class metrics
            for class_name in class_names:
                row_data[f'{class_name}_F1'] = f"{report[class_name]['f1-score']:.4f}"
                row_data[f'{class_name}_Precision'] = f"{report[class_name]['precision']:.4f}"
                row_data[f'{class_name}_Recall'] = f"{report[class_name]['recall']:.4f}"
            
            summary_data.append(row_data)
    
    summary_df = pd.DataFrame(summary_data)
    
    print("\n" + "="*150)
    print("EnSRA OPTIMIZATION SUMMARY")
    print("="*150)
    print(summary_df.to_string(index=False))
    
    # Save to CSV
    summary_df.to_csv('optimization_summary.csv', index=False)
    
    return summary_df


def compare_optimized_vs_baseline(optimized_results, baseline_results, model_names):
    """Compare optimized results with baseline"""
    print(f"\n{'='*80}")
    print("OPTIMIZED vs BASELINE COMPARISON")
    print(f"{'='*80}")
    
    comparison_data = []
    improvements = []
    
    for model_name in model_names:
        if model_name in optimized_results and model_name in baseline_results:
            optimized_acc = optimized_results[model_name]
            baseline_acc = baseline_results[model_name]
            improvement = (optimized_acc - baseline_acc) * 100
            
            comparison_data.append({
                'Model': model_name.upper(),
                'Baseline_Accuracy': f"{baseline_acc:.4f}",
                'Optimized_Accuracy': f"{optimized_acc:.4f}",
                'Improvement': f"{improvement:.2f}%"
            })
            improvements.append(improvement)
    
    comparison_df = pd.DataFrame(comparison_data)
    print(comparison_df.to_string(index=False))
    
    # Create visualization
    plt.figure(figsize=(14, 8))
    
    models = [row['Model'] for row in comparison_data]
    baseline_accs = [float(row['Baseline_Accuracy']) for row in comparison_data]
    optimized_accs = [float(row['Optimized_Accuracy']) for row in comparison_data]
    
    x = np.arange(len(models))
    width = 0.35
    
    bars1 = plt.bar(x - width/2, baseline_accs, width, label='Baseline', 
                   color='lightcoral', alpha=0.8)
    bars2 = plt.bar(x + width/2, optimized_accs, width, label='EnSRA Optimized', 
                   color='skyblue', alpha=0.8)
    
    plt.xlabel('Models', fontsize=12, fontweight='bold')
    plt.ylabel('Test Accuracy', fontsize=12, fontweight='bold')
    plt.title('Baseline vs EnSRA Optimized Model Performance', fontsize=14, fontweight='bold')
    plt.xticks(x, models)
    plt.legend()
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                    f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
    
    # Add improvement arrows
    for i, improvement in enumerate(improvements):
        if improvement > 0:
            plt.annotate(f'+{improvement:.1f}%', 
                        xy=(i, max(baseline_accs[i], optimized_accs[i]) + 0.02),
                        ha='center', fontweight='bold', color='green', fontsize=10)
    
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('optimized_vs_baseline_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print summary statistics
    avg_improvement = np.mean(improvements)
    print(f"\nAverage Improvement: {avg_improvement:.2f}%")
    print(f"Best Improvement: {max(improvements):.2f}%")
    print(f"Models Improved: {sum(1 for imp in improvements if imp > 0)}/{len(improvements)}")


if __name__ == "__main__":
    main()