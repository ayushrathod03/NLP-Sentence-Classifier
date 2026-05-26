import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
# Native metrics implementation (removes sklearn dependency)
import numpy as np

from src.preprocessing import Vocabulary, TextVectorizer

class SentenceDataset(Dataset):
    """
    Custom PyTorch Dataset for sentence classification.
    """
    def __init__(self, texts: list[str], labels: list[str], label_to_idx: dict, vectorizer: TextVectorizer, method: str = "bow"):
        self.texts = texts
        self.labels = [label_to_idx[lbl] for lbl in labels]
        self.vectorizer = vectorizer
        self.method = method
        
    def __len__(self):
        return len(self.texts)
        
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        # Vectorize text on-the-fly or we can pre-compute it.
        # On-the-fly vectorization is clean and supports different methods.
        vector = self.vectorizer.transform(text, method=self.method)
        return vector, label


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float,
    weight_decay: float,
    optimizer_name: str = "adam",
    device: str = "cpu",
    epoch_callback=None
) -> dict:
    """
    Trains the given PyTorch model.
    Runs a validation step after each epoch and gathers history metrics.
    Supports a callback function for real-time reporting.
    """
    model.to(device)
    
    # Define Loss and Optimizer
    criterion = nn.CrossEntropyLoss()
    if optimizer_name.lower() == "adam":
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        optimizer = optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay)
        
    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": []
    }
    
    for epoch in range(1, epochs + 1):
        # Training Phase
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total_train += targets.size(0)
            correct_train += (predicted == targets).sum().item()
            
        epoch_train_loss = running_loss / total_train
        epoch_train_acc = correct_train / total_train
        
        # Validation Phase
        model.eval()
        running_val_loss = 0.0
        correct_val = 0
        total_val = 0
        
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                
                running_val_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs, 1)
                total_val += targets.size(0)
                correct_val += (predicted == targets).sum().item()
                
        epoch_val_loss = running_val_loss / total_val
        epoch_val_acc = correct_val / total_val
        
        # Save metrics
        history["train_loss"].append(epoch_train_loss)
        history["train_acc"].append(epoch_train_acc)
        history["val_loss"].append(epoch_val_loss)
        history["val_acc"].append(epoch_val_acc)
        
        # Call status update callback if provided
        if epoch_callback:
            epoch_callback(epoch, epoch_train_loss, epoch_train_acc, epoch_val_loss, epoch_val_acc)
            
    return history


def evaluate_model(model: nn.Module, loader: DataLoader, class_names: list[str], device: str = "cpu") -> dict:
    """
    Evaluates the model on a test/validation loader, generating a classification report and confusion matrix.
    Removes the dependency on scikit-learn.
    """
    model.eval()
    model.to(device)
    
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.numpy())
            
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    
    num_classes = len(class_names)
    total_samples = len(all_targets)
    
    # Compute Confusion Matrix from scratch
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(all_targets, all_preds):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
            
    # Compute classification report from scratch
    report = {}
    macro_precision = 0.0
    macro_recall = 0.0
    macro_f1 = 0.0
    
    for idx, name in enumerate(class_names):
        tp = cm[idx, idx]
        fp = cm[:, idx].sum() - tp
        fn = cm[idx, :].sum() - tp
        support = int(cm[idx, :].sum())
        
        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        
        report[name] = {
            "precision": precision,
            "recall": recall,
            "f1-score": f1,
            "support": support
        }
        
        macro_precision += precision
        macro_recall += recall
        macro_f1 += f1
        
    macro_precision /= num_classes
    macro_recall /= num_classes
    macro_f1 /= num_classes
    
    report["macro avg"] = {
        "precision": macro_precision,
        "recall": macro_recall,
        "f1-score": macro_f1,
        "support": total_samples
    }
    
    correct = int(np.diag(cm).sum())
    accuracy = float(correct / total_samples) if total_samples > 0 else 0.0
    report["accuracy"] = accuracy
    
    return {
        "accuracy": accuracy,
        "confusion_matrix": cm.tolist(),
        "report": report
    }
