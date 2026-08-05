# ============================================================
# RESNET-18 WITH CBAM FOR 4-CLASS KUB X-RAY CLASSIFICATION
# ============================================================
import os, time, copy
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from PIL import Image
import cv2

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, transforms, models
from torchvision.models.feature_extraction import create_feature_extractor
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
print(f"Number of classes: {num_classes}")

# Check if it's 4 classes
if num_classes != 4:
    print(f"⚠️ Warning: Expected 4 classes, but found {num_classes}")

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
# CBAM MODULES (SAME AS YOUR STRUCTURE)
# ============================================================

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // reduction, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // reduction, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        return self.sigmoid(avg_out + max_out)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size,
                               padding=(kernel_size-1)//2,
                               bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv1(x_cat))

class CBAM(nn.Module):
    def __init__(self, in_planes):
        super().__init__()
        self.channel_att = ChannelAttention(in_planes)
        self.spatial_att = SpatialAttention()
    
    def forward(self, x):
        out = x * self.channel_att(x)
        out = out * self.spatial_att(out)
        return out

# ============================================================
# RESNET-18 WITH CBAM (4 CLASSES)
# ============================================================

class ResNet18_CBAM(nn.Module):
    def __init__(self, num_classes=4, pretrained=True):
        super().__init__()
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features = nn.Sequential(
            self.backbone.conv1,
            self.backbone.bn1,
            self.backbone.relu,
            self.backbone.maxpool,
            self.backbone.layer1,
            self.backbone.layer2,
            self.backbone.layer3,
            self.backbone.layer4
        )  # output channels = 512
        self.cbam = CBAM(512)
        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.classifier = nn.Linear(512, num_classes)  # num_classes = 4
    
    def forward(self, x):
        x = self.features(x)
        x = self.cbam(x)
        x = self.pool(x).view(x.size(0), -1)
        x = self.classifier(x)
        return x

# ============================================================
# INITIALIZE MODEL
# ============================================================
model = ResNet18_CBAM(num_classes=num_classes, pretrained=True)
model = model.to(device)

# Count total and trainable parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\n📊 Model Summary:")
print(f"  Architecture: ResNet-18 + CBAM")
print(f"  Number of Classes: {num_classes}")
print(f"  Total parameters: {total_params:,}")
print(f"  Trainable parameters: {trainable_params:,}")
print(f"  CBAM parameters: {sum(p.numel() for p in model.cbam.parameters()):,}")

# Unfreeze all layers for fine-tuning
for param in model.parameters():
    param.requires_grad = True

# ============================================================
# LOSS + OPTIMIZER
# ============================================================
counts = np.zeros(num_classes, dtype=np.int64)
for t in train_targets: 
    counts[t] += 1

inv_freq = 1.0 / counts
class_weights = torch.tensor(inv_freq, dtype=torch.float, device=device)
criterion = nn.CrossEntropyLoss(weight=class_weights)

# Different learning rates for different parts
optimizer = optim.AdamW([
    {'params': model.features.parameters(), 'lr': LR_FEATURES},
    {'params': model.cbam.parameters(), 'lr': LR_CLASSIFIER},
    {'params': model.classifier.parameters(), 'lr': LR_CLASSIFIER}
], weight_decay=WEIGHT_DECAY)

scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

# ============================================================
# TRAINING LOOP (NO EARLY STOPPING)
# ============================================================
train_losses, val_losses = [], []
train_accs, val_accs = [], []

best_val_loss = float("inf")
best_wts = None

print("\n" + "="*60)
print("🚀 STARTING TRAINING WITH RESNET-18 + CBAM (4 Classes)")
print("="*60 + "\n")

for epoch in range(1, EPOCHS + 1):
    epoch_start = time.time()
    
    # ----- TRAIN -----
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

    # ----- VALIDATION -----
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

    # Save metrics
    train_losses.append(tr_loss)
    val_losses.append(val_loss)
    train_accs.append(tr_acc)
    val_accs.append(val_acc)

    epoch_time = time.time() - epoch_start
    print(f"Epoch {epoch:2d}/{EPOCHS} | Train Acc: {tr_acc:.4f} | Val Acc: {val_acc:.4f} | "
          f"Train Loss: {tr_loss:.4f} | Val Loss: {val_loss:.4f} | Time: {epoch_time:.1f}s")

    scheduler.step()

    # Save best model
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_wts = copy.deepcopy(model.state_dict())
        torch.save(best_wts, "best_resnet18_cbam_4class.pth")
        print(f"  ✔ Saved new best model (Val Loss: {val_loss:.4f})")

print("\n" + "="*60)
print("🎯 TRAINING COMPLETED!")
print("="*60)

# Load best model
if best_wts is not None:
    model.load_state_dict(best_wts)
    print("✅ Best model loaded")
else:
    print("⚠️ Warning: No best model found, using current weights")

# ============================================================
# PLOT LOSS & ACCURACY CURVES
# ============================================================
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Val Loss')
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss Curve (ResNet-18 + CBAM - 4 Classes)")
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1,2,2)
plt.plot(train_accs, label='Train Acc')
plt.plot(val_accs, label='Val Acc')
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Accuracy Curve (ResNet-18 + CBAM - 4 Classes)")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("training_curves_cbam_4class.png", dpi=300, bbox_inches='tight')
plt.show()

print("📈 Training curves saved as training_curves_cbam_4class.png")

# ============================================================
# TEST EVALUATION
# ============================================================
print("\n" + "="*60)
print("🧪 TEST EVALUATION (4 Classes)")
print("="*60)

y_true, y_pred, y_prob = [], [], []
model.eval()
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

# ============================================================
# METRICS
# ============================================================
acc = accuracy_score(y_true, y_pred)
bal_acc = balanced_accuracy_score(y_true, y_pred)
macro_f1 = f1_score(y_true, y_pred, average='macro')
weighted_f1 = f1_score(y_true, y_pred, average='weighted')

print("\n📊 TEST METRICS:")
print(f"  Accuracy           : {acc:.4f}")
print(f"  Balanced Accuracy  : {bal_acc:.4f}")
print(f"  Macro F1 Score     : {macro_f1:.4f}")
print(f"  Weighted F1 Score  : {weighted_f1:.4f}")

# Per-class metrics
print("\n📋 CLASSIFICATION REPORT:")
print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

# ============================================================
# CONFUSION MATRIX
# ============================================================
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8,6))
plt.imshow(cm, cmap='Blues')
plt.colorbar()
plt.title("Confusion Matrix — ResNet-18 + CBAM (4 Classes)")
plt.xticks(range(num_classes), class_names, rotation=45)
plt.yticks(range(num_classes), class_names)

# Add text annotations
for i in range(num_classes):
    for j in range(num_classes):
        plt.text(j, i, cm[i, j], 
                ha='center', va='center', 
                color='red' if cm[i, j] < cm.max()/2 else 'white',
                fontsize=12, fontweight='bold')

plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig("confusion_matrix_cbam_4class.png", dpi=300, bbox_inches='tight')
plt.show()

# ============================================================
# ROC-AUC CURVES (Multi-class)
# ============================================================
y_bin = label_binarize(y_true, classes=list(range(num_classes)))
plt.figure(figsize=(8,6))

for i in range(num_classes):
    fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
    auc_score = roc_auc_score(y_bin[:, i], y_prob[:, i])
    plt.plot(fpr, tpr, label=f"{class_names[i]} (AUC={auc_score:.3f})", linewidth=2)

plt.plot([0,1], [0,1], 'k--', alpha=0.5)
plt.title("ROC Curves — ResNet-18 + CBAM (4 Classes)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc='lower right')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("roc_curves_cbam_4class.png", dpi=300, bbox_inches='tight')
plt.show()

print("✅ ROC curves saved")

# ============================================================
# GRAD-CAM VISUALIZATION
# ============================================================
print("\n" + "="*60)
print("🔍 GENERATING GRAD-CAM VISUALIZATIONS")
print("="*60)

# For Grad-CAM with our custom model
class GradCAMWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        
    def forward(self, x):
        x = self.model.features(x)
        x = self.model.cbam(x)
        return x

return_nodes = {'0': 'features'}
gradcam_model = create_feature_extractor(GradCAMWrapper(model), return_nodes=return_nodes)
gradcam_model.eval()

def generate_gradcam(img_tensor, target_class):
    img_tensor = img_tensor.unsqueeze(0).to(device)
    img_tensor.requires_grad = True
    
    out_dict = gradcam_model(img_tensor)
    conv_out = out_dict['features']
    
    x = model.pool(conv_out)
    x = x.view(x.size(0), -1)
    out = model.classifier(x)
    
    model.zero_grad()
    out[0, target_class].backward(retain_graph=True)
    
    grads = torch.autograd.grad(out[0, target_class], conv_out)[0]
    pooled_grads = torch.mean(grads, dim=[0, 2, 3])
    
    conv_out = conv_out.squeeze(0)
    for i in range(conv_out.shape[0]):
        conv_out[i, :, :] *= pooled_grads[i]
    
    heatmap = conv_out.mean(dim=0).cpu().detach().numpy()
    heatmap = np.maximum(heatmap, 0)
    heatmap /= np.max(heatmap) + 1e-8
    
    return heatmap

def overlay_heatmap(img_path, heatmap, save_path, title):
    img = Image.open(img_path).convert("RGB")
    img_np = np.array(img.resize((IMG_SIZE, IMG_SIZE)))
    
    heatmap = cv2.resize(heatmap, (IMG_SIZE, IMG_SIZE))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    superimposed = (0.5 * img_np + 0.5 * heatmap).astype(np.uint8)
    
    plt.figure(figsize=(8, 6))
    plt.imshow(superimposed)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

os.makedirs("gradcam_samples_cbam_4class", exist_ok=True)

print("Generating Grad-CAM visualizations...")
for cls_idx, cls_name in enumerate(class_names):
    print(f"  Processing class: {cls_name}")
    imgs_done = 0
    
    for path, label in test_dataset.samples:
        if label == cls_idx and imgs_done < 2:
            try:
                img = Image.open(path).convert("RGB")
                tensor = test_transform(img)
                heatmap = generate_gradcam(tensor, cls_idx)
                
                save_path = f"gradcam_samples_cbam_4class/{cls_name}_{imgs_done+1}.png"
                title = f"{cls_name} (ResNet-18 + CBAM - 4 Classes)"
                overlay_heatmap(path, heatmap, save_path, title)
                
                imgs_done += 1
                print(f"    ✓ Saved sample {imgs_done}")
                
            except Exception as e:
                print(f"    ✗ Error processing sample: {e}")

print("\n✅ Grad-CAM visualizations saved to gradcam_samples_cbam_4class/")

# ============================================================
# MODEL SUMMARY AND SAVE
# ============================================================
print("\n" + "="*60)
print("📁 SAVING FINAL MODEL")
print("="*60)

torch.save({
    'model_state_dict': model.state_dict(),
    'class_names': class_names,
    'num_classes': num_classes,
    'img_size': IMG_SIZE,
    'test_accuracy': acc,
    'balanced_accuracy': bal_acc,
    'macro_f1': macro_f1,
    'weighted_f1': weighted_f1,
    'architecture': 'ResNet-18 + CBAM (4 Classes)',
    'cbam_params': sum(p.numel() for p in model.cbam.parameters())
}, "resnet18_cbam_4class_full_model.pth")

print("✅ Full model saved as resnet18_cbam_4class_full_model.pth")

# ============================================================
# FINAL SUMMARY
# ============================================================
print("\n" + "="*60)
print("📊 FINAL SUMMARY — ResNet-18 + CBAM (4 Classes)")
print("="*60)

print(f"""
Model Configuration:
  • Architecture: ResNet-18 + CBAM (Channel & Spatial Attention)
  • Input Size: {IMG_SIZE}x{IMG_SIZE}
  • Number of Classes: {num_classes}
  • Classes: {class_names}

CBAM Configuration:
  • Channel Attention: Reduction ratio = 16
  • Spatial Attention: Kernel size = 7x7
  • Location: After layer4, before global pooling
  • CBAM Parameters: {sum(p.numel() for p in model.cbam.parameters()):,}

Performance Metrics:
  • Test Accuracy: {acc*100:.2f}%
  • Balanced Accuracy: {bal_acc*100:.2f}%
  • Macro F1-Score: {macro_f1:.4f}
  • Weighted F1-Score: {weighted_f1:.4f}

Training Configuration:
  • Epochs: {EPOCHS}
  • Batch Size: {BATCH_SIZE}
  • Learning Rate (Features): {LR_FEATURES}
  • Learning Rate (CBAM/Classifier): {LR_CLASSIFIER}
  • Weight Decay: {WEIGHT_DECAY}
  • Early Stopping: Disabled

Total Parameters: {total_params:,}
Trainable Parameters: {trainable_params:,}

Files Generated:
  ✓ best_resnet18_cbam_4class.pth (best weights)
  ✓ resnet18_cbam_4class_full_model.pth (full model)
  ✓ training_curves_cbam_4class.png
  ✓ confusion_matrix_cbam_4class.png
  ✓ roc_curves_cbam_4class.png
  ✓ gradcam_samples_cbam_4class/ (visualizations)
""")

print("="*60)
print("🎉 RESNET-18 WITH CBAM (4 CLASSES) INTEGRATION COMPLETE!")
print("="*60)