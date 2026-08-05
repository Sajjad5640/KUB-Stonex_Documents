# ============================================================
# MODEL — ConvNeXt-Tiny for Kidney/Ureter/Bladder Stone X-ray Classification
# ============================================================
import os, copy, time
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from PIL import Image

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, transforms, models
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    balanced_accuracy_score, f1_score, roc_auc_score, roc_curve
)
from sklearn.preprocessing import label_binarize
from sklearn.model_selection import train_test_split

# ============================================================
# CONFIG
# ============================================================
AUGMENTED_TRAIN_DIR = "/kaggle/working/Train_Augmented"
TEST_DIR = "/kaggle/input/yolodataset/yolo/Test"

BATCH_SIZE = 16
EPOCHS = 50
LR_CLASSIFIER = 1e-4
LR_FEATURES = 1e-5
WEIGHT_DECAY = 1e-4
PATIENCE = 5
IMG_SIZE = 384
NUM_WORKERS = 4

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ============================================================
# TRANSFORMS
# ============================================================
train_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(5),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.RandomApply([transforms.GaussianBlur(3)], p=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

test_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ============================================================
# DATASETS
# ============================================================
full_train_dataset = datasets.ImageFolder(AUGMENTED_TRAIN_DIR, transform=train_transform)
test_dataset = datasets.ImageFolder(TEST_DIR, transform=test_transform)
class_names = full_train_dataset.classes
num_classes = len(class_names)
print("Classes:", class_names)

targets = np.array([y for _, y in full_train_dataset.samples])
idx = np.arange(len(full_train_dataset))
train_idx, val_idx = train_test_split(idx, test_size=0.15, stratify=targets, random_state=42)

train_ds = Subset(full_train_dataset, train_idx)
val_folder = datasets.ImageFolder(AUGMENTED_TRAIN_DIR, transform=test_transform)
val_ds = Subset(val_folder, val_idx)

train_targets = [full_train_dataset.samples[i][1] for i in train_idx]
class_count_train = Counter(train_targets)
print("Train class counts:", class_count_train)

sample_weights = [1.0 / class_count_train[t] for t in train_targets]
sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=NUM_WORKERS)
val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
test_loader  = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

# ============================================================
# MODEL — Swin Transformer Tiny
# ============================================================
from torchvision.models import swin_s, Swin_S_Weights
model = swin_s(weights=Swin_S_Weights.IMAGENET1K_V1)


# Replace classifier
in_features = model.head.in_features
model.head = nn.Linear(in_features, num_classes)

model = model.to(device)

# Unfreeze all layers
for param in model.parameters():
    param.requires_grad = True

print("✔ Swin Transformer Tiny Loaded")


# ============================================================
# LOSS + OPTIMIZER
# ============================================================
counts = np.zeros(num_classes, dtype=np.int64)
for t in train_targets: counts[t] += 1
inv_freq = 1.0 / counts
class_weights = torch.tensor(inv_freq, dtype=torch.float, device=device)
criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = optim.AdamW(model.parameters(), lr=LR_CLASSIFIER, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# ============================================================
# TRAINING LOOP
# ============================================================
train_losses, val_losses = [], []
train_accs, val_accs = [], []

best_val_loss = float("inf")
best_wts = None

for epoch in range(1, EPOCHS+1):
    model.train()
    tr_loss, tr_correct, total = 0, 0, 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        _, preds = torch.max(out, 1)
        tr_loss += loss.item() * imgs.size(0)
        tr_correct += (preds == labels).sum().item()
        total += labels.size(0)
    tr_loss /= total
    tr_acc = tr_correct / total

    # Validation
    model.eval()
    val_loss, val_correct, total_v = 0, 0, 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out = model(imgs)
            loss = criterion(out, labels)
            _, preds = torch.max(out, 1)
            val_loss += loss.item() * imgs.size(0)
            val_correct += (preds == labels).sum().item()
            total_v += labels.size(0)
    val_loss /= total_v
    val_acc = val_correct / total_v

    train_losses.append(tr_loss)
    val_losses.append(val_loss)
    train_accs.append(tr_acc)
    val_accs.append(val_acc)

    print(f"Epoch {epoch}/{EPOCHS} | Train Acc: {tr_acc:.4f} | Val Acc: {val_acc:.4f} | "
          f"Train Loss: {tr_loss:.4f} | Val Loss: {val_loss:.4f}")

    scheduler.step()
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_wts = copy.deepcopy(model.state_dict())
        torch.save(best_wts, "best_swin-transformer.pth")
        print("✔ Saved new best model")

model.load_state_dict(best_wts)
print("\n🎯 Training Completed!\n")

# ============================================================
# Plot curves
# ============================================================
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Val Loss')
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Loss Curve"); plt.legend()
plt.subplot(1,2,2)
plt.plot(train_accs, label='Train Acc')
plt.plot(val_accs, label='Val Acc')
plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.title("Accuracy Curve"); plt.legend()
plt.tight_layout()
plt.savefig("training_curves_convnext.png")
plt.show()

# ============================================================
# Test metrics
# ============================================================
y_true, y_pred, y_prob = [], [], []
with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.to(device), labels.to(device)
        out = model(imgs)
        probs = torch.softmax(out, dim=1)
        preds = torch.argmax(probs, dim=1)
        y_true.extend(labels.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())
        y_prob.append(probs.cpu().numpy())
y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_prob = np.vstack(y_prob)

acc = accuracy_score(y_true, y_pred)
bal_acc = balanced_accuracy_score(y_true, y_pred)
macro_f1 = f1_score(y_true, y_pred, average='macro')

print("\n=== 🧠 TEST METRICS ===")
print(f"Accuracy: {acc:.4f} | Balanced Acc: {bal_acc:.4f} | Macro F1: {macro_f1:.4f}")
print("\nClassification Report:\n", classification_report(y_true, y_pred, target_names=class_names))

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8,6))
plt.imshow(cm, cmap='Blues')
plt.xticks(range(num_classes), class_names, rotation=45)
plt.yticks(range(num_classes), class_names)
for i in range(num_classes):
    for j in range(num_classes):
        plt.text(j, i, cm[i,j], ha='center', va='center', color='red')
plt.xlabel("Predicted"); plt.ylabel("True")
plt.tight_layout()
plt.show()

# ROC curves
y_bin = label_binarize(y_true, classes=list(range(num_classes)))
plt.figure(figsize=(8,6))
for i in range(num_classes):
    fpr, tpr, _ = roc_curve(y_bin[:,i], y_prob[:,i])
    auc = roc_auc_score(y_bin[:,i], y_prob[:,i])
    plt.plot(fpr, tpr, label=f"{class_names[i]} (AUC={auc:.3f})")
plt.plot([0,1],[0,1],'k--'); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC Curves"); plt.legend(); plt.grid(True)
plt.show()
