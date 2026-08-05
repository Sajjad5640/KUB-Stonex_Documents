# -----------------------
# Imports
# -----------------------

import os, time, copy, subprocess
import numpy as np
import matplotlib.pyplot as plt
import psutil

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast

from torchvision import transforms, models
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

# -----------------------
# Config
# -----------------------

TRAIN_DIR = "/kaggle/working/Train_Augmented_Organs/bladder"
TEST_DIR  = "/kaggle/input/checkedyolocrop/Bladder Classification1/Bladder Classification1/Test_Bladder"

IMG_SIZE = 512
BATCH_SIZE = 16
EPOCHS = 50
LR = 1e-4
SEED = 42
SAVE_DIR = "/kaggle/working"
os.makedirs(SAVE_DIR, exist_ok=True)

CPU_POWER_WATTS = 45.0
RAM_POWER_WATTS = 8.0
GRID_EMISSION_FACTOR = 0.475  # kg CO2 per kWh

# -----------------------
# Device
# -----------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# -----------------------
# Transforms
# -----------------------

mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]

train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8,1.0)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

test_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

# -----------------------
# Datasets & Dataloaders
# -----------------------

full_train = ImageFolder(TRAIN_DIR, transform=train_tf)
test_ds = ImageFolder(TEST_DIR, transform=test_tf)

num_total = len(full_train)
val_size = int(0.15 * num_total)
train_size = num_total - val_size
generator = torch.Generator().manual_seed(SEED)
train_ds, val_ds = random_split(full_train, [train_size, val_size], generator=generator)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

classes = full_train.classes
num_classes = len(classes)
print(f"Classes ({num_classes}): {classes}")
print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")

# -----------------------
# CBAM Modules
# -----------------------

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

# -----------------------
# ResNet-18 + CBAM
# -----------------------

class ResNet18_CBAM(nn.Module):
    def __init__(self, num_classes=2, pretrained=True):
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
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.cbam(x)
        x = self.pool(x).view(x.size(0), -1)
        x = self.classifier(x)
        return x

model = ResNet18_CBAM(num_classes=num_classes, pretrained=True).to(device)

# -----------------------
# Model Summary
# -----------------------

from torchinfo import summary
summary(model, input_size=(BATCH_SIZE, 3, IMG_SIZE, IMG_SIZE))

# -----------------------
# Loss, optimizer, GradScaler
# -----------------------

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)
scaler = GradScaler(device="cuda")

# -----------------------
# GPU power helper
# -----------------------

def read_gpu_power_watts():
    if not torch.cuda.is_available():
        return None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL
        )
        s = out.decode().strip().splitlines()[0].strip()
        return float(s)
    except:
        return None

# -----------------------
# Training loop + energy/time tracking
# -----------------------

# The same loop from EfficientNetB0 can be reused
# Just replace "EfficientNetB0_CBAM" with "ResNet18_CBAM" as done above
# Everything else (GradScaler, energy calculation, plotting, evaluation) remains identical

# Training loop structure (template)
best_loss = float("inf")
best_model_wts = copy.deepcopy(model.state_dict())

train_losses, val_losses = [], []
train_accs, val_accs = [], []
epoch_times = []

total_energy_gpu_kwh = 0.0
total_energy_cpu_kwh = 0.0
total_energy_ram_kwh = 0.0

start_time = time.time()

for epoch in range(1, EPOCHS+1):
    epoch_start = time.time()
    p_gpu_start = read_gpu_power_watts()
    
    # ----- train -----
    model.train()
    running_loss = 0.0
    running_correct = 0
    running_total = 0
    
    for images, labels in train_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        
        optimizer.zero_grad()
        with autocast(device_type=device.type):
            outputs = model(images)
            loss = criterion(outputs, labels)
        
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        running_correct += (preds == labels).sum().item()
        running_total += labels.size(0)
    
    train_loss = running_loss / running_total
    train_acc = running_correct / running_total
    train_losses.append(train_loss)
    train_accs.append(train_acc)
    
    # ----- val -----
    model.eval()
    val_loss_sum = 0.0
    val_correct = 0
    val_total = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            val_loss_sum += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            val_correct += (preds == labels).sum().item()
            val_total += labels.size(0)
    
    val_loss = val_loss_sum / val_total
    val_acc = val_correct / val_total
    val_losses.append(val_loss)
    val_accs.append(val_acc)
    
    # Save best model
    if val_loss < best_loss:
        best_loss = val_loss
        best_model_wts = copy.deepcopy(model.state_dict())
    
    # ----- energy/time -----
    p_gpu_end = read_gpu_power_watts()
    epoch_seconds = time.time() - epoch_start
    epoch_times.append(epoch_seconds)
    
    if p_gpu_start is not None and p_gpu_end is not None:
        avg_gpu_w = (p_gpu_start + p_gpu_end) / 2.0
    elif p_gpu_start is not None:
        avg_gpu_w = p_gpu_start
    elif p_gpu_end is not None:
        avg_gpu_w = p_gpu_end
    else:
        avg_gpu_w = 50.0
    
    total_energy_gpu_kwh += (avg_gpu_w * epoch_seconds) / 3_600_000.0
    cpu_pct = psutil.cpu_percent(interval=0.05) / 100.0
    ram_pct = psutil.virtual_memory().percent / 100.0
    total_energy_cpu_kwh += (CPU_POWER_WATTS * cpu_pct * epoch_seconds) / 3_600_000.0
    total_energy_ram_kwh += (RAM_POWER_WATTS * ram_pct * epoch_seconds) / 3_600_000.0
    
    print(f"[Epoch {epoch}/{EPOCHS}] TrainLoss={train_loss:.4f} TrainAcc={train_acc:.4f} | ValLoss={val_loss:.4f} ValAcc={val_acc:.4f} | Time={epoch_seconds:.1f}s")

total_training_time = time.time() - start_time
print(f"\nTotal training time: {total_training_time/60.0:.2f} minutes")

# Restore best weights and save
model.load_state_dict(best_model_wts)
save_path = os.path.join(SAVE_DIR, "best_resnet18_cbam aug.pth")
torch.save(model.state_dict(), save_path)
print("Saved best model to:", save_path)
# -----------------------
# Loss & Accuracy Plots
# -----------------------
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Loss Curve"); plt.legend(); plt.grid(True)

plt.subplot(1,2,2)
plt.plot(train_accs, label="Train Acc")
plt.plot(val_accs, label="Val Acc")
plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.title("Accuracy Curve"); plt.legend(); plt.grid(True)
plt.tight_layout()
plt.show()

# -----------------------
# Test Evaluation
# -----------------------
model.eval()
all_preds, all_labels, all_probs = [], [], []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1)
        all_preds.extend(preds.tolist())
        all_labels.extend(labels.numpy().tolist())
        all_probs.append(probs)

all_probs = np.vstack(all_probs) if all_probs else np.zeros((len(all_labels), num_classes))
all_preds = np.array(all_preds)
all_labels = np.array(all_labels)

# Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(6,6))
disp = ConfusionMatrixDisplay(cm, display_labels=classes)
disp.plot(cmap=plt.cm.Blues, values_format="d")
plt.title("Confusion Matrix")
plt.show()

# Classification Report
print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(all_labels, all_preds, target_names=classes, digits=4))

# Test accuracy
test_acc = (all_preds==all_labels).mean()
print(f"\nTest Accuracy: {test_acc:.4f}")

# ROC & AUC
plt.figure(figsize=(7,6))
if num_classes==2:
    y_score_pos = all_probs[:,1]
    fpr, tpr, _ = roc_curve(all_labels, y_score_pos)
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"AUC={roc_auc:.4f}")
else:
    y_true_bin = label_binarize(all_labels, classes=list(range(num_classes)))
    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:,i], all_probs[:,i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{classes[i]} (AUC={roc_auc:.4f})")

plt.plot([0,1],[0,1],'k--')
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.title("ROC Curve")
plt.legend(loc="lower right"); plt.grid(True)
plt.show()

# -----------------------
# Hardware & Energy Summary
# -----------------------
total_kwh = total_energy_gpu_kwh + total_energy_cpu_kwh + total_energy_ram_kwh
co2_kg = total_kwh * GRID_EMISSION_FACTOR

print("\n===== HARDWARE & ENERGY SUMMARY =====")
gpu_power_now = read_gpu_power_watts()
if gpu_power_now is not None: print(f"GPU power sample (W): {gpu_power_now:.2f}")
print(f"Total GPU energy (kWh): {total_energy_gpu_kwh:.6f}")
print(f"Total CPU energy (kWh): {total_energy_cpu_kwh:.6f}")
print(f"Total RAM energy (kWh): {total_energy_ram_kwh:.6f}")
print(f"-> TOTAL energy (kWh): {total_kwh:.6f}")
print(f"Estimated CO2 (kg): {co2_kg:.4f}")
print("=====================================")
