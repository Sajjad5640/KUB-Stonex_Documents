# -----------------------
# Imports
# -----------------------

import os, time, copy, subprocess
import numpy as np
import matplotlib.pyplot as plt
import psutil
import torch
import torch.nn as nn
from torchvision import transforms, models
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report, 
                             confusion_matrix, roc_curve, auc, accuracy_score,
                             precision_score, recall_score, f1_score)
from sklearn.preprocessing import label_binarize
from scipy import stats
from scipy.stats import norm
from statsmodels.stats.contingency_tables import mcnemar
import warnings
warnings.filterwarnings('ignore')

# -----------------------
# Config - EVALUATION ONLY (No Training)
# -----------------------

TEST_DIR = "/kaggle/input/checkedyolocrop/Bladder Classification1/Bladder Classification1/Test_Bladder"
MODEL_PATH = "/kaggle/input/models/sajjadplays/bladdercrop-model/pytorch/default/1/best_resnet18_binary_bladder_crop aug.pth"  # Your trained model
BASELINE_MODEL_PATH = None  # Set to baseline model path if you have one

IMG_SIZE = 512
BATCH_SIZE = 32
SEED = 42
NUM_BOOTSTRAP = 1000
SAVE_DIR = "/kaggle/working"
os.makedirs(SAVE_DIR, exist_ok=True)

# -----------------------
# Device
# -----------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# -----------------------
# Define Model Architecture (ResNet-18 pretrained)
# -----------------------

def create_model(num_classes=2):
    """Create ResNet-18 model with pretrained weights"""
    resnet18_weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=resnet18_weights)
    # Replace classifier for binary/multi-class classification
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

# -----------------------
# Load Data
# -----------------------

mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]

test_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean, std),
])

print("Loading test dataset...")
test_ds = ImageFolder(TEST_DIR, transform=test_tf)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, 
                         num_workers=2, pin_memory=True)

classes = test_ds.classes
num_classes = len(classes)
print(f"✓ Classes found: {classes}")
print(f"✓ Test samples: {len(test_ds)}")

# Verify the classes match your expectations
expected_classes = ['Kidney_Stone', 'Normal_Kidney']
if sorted(classes) == sorted(expected_classes):
    print("✓ Classes match expected: Kidney_Stone, Normal_Kidney")
else:
    print(f"⚠ Warning: Classes found: {classes}, Expected: {expected_classes}")

# -----------------------
# Load Model
# -----------------------

print("\nLoading model...")
model = create_model(num_classes=num_classes).to(device)

# Check if model file exists
if os.path.exists(MODEL_PATH):
    print(f"✓ Model found at: {MODEL_PATH}")
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    print("✓ Model loaded successfully!")
else:
    print(f"❌ ERROR: Model file not found at: {MODEL_PATH}")
    print("Please check the path and try again.")
    exit(1)

# Load baseline model if specified
baseline_model = None
if BASELINE_MODEL_PATH and os.path.exists(BASELINE_MODEL_PATH):
    print(f"\nLoading baseline model from: {BASELINE_MODEL_PATH}")
    baseline_model = create_model(num_classes=num_classes).to(device)
    baseline_model.load_state_dict(torch.load(BASELINE_MODEL_PATH, map_location=device))
    baseline_model.eval()
    print("✓ Baseline model loaded successfully!")

# -----------------------
# Make Predictions
# -----------------------

def get_predictions(model, loader):
    """Get predictions and probabilities from model"""
    all_preds, all_labels, all_probs = [], [], []
    
    with torch.no_grad():
        for images, labels in loader:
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
    
    return all_preds, all_labels, all_probs

print("\n🔮 Making predictions on test set...")
preds, labels, probs = get_predictions(model, test_loader)
print(f"✓ Predictions completed for {len(labels)} samples")

if baseline_model is not None:
    baseline_preds, _, baseline_probs = get_predictions(baseline_model, test_loader)
    print(f"✓ Baseline predictions completed")

# -----------------------
# 1. Basic Metrics
# -----------------------

accuracy = accuracy_score(labels, preds)
precision = precision_score(labels, preds, average='weighted')
recall = recall_score(labels, preds, average='weighted')
f1 = f1_score(labels, preds, average='weighted')

print("\n" + "="*60)
print("📊 MODEL PERFORMANCE METRICS")
print("="*60)
print(f"✅ Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"✅ Precision: {precision:.4f}")
print(f"✅ Recall:    {recall:.4f}")
print(f"✅ F1-Score:  {f1:.4f}")
print("="*60)

# Detailed classification report
print("\n📋 Classification Report:")
print(classification_report(labels, preds, target_names=classes, digits=4))

# -----------------------
# 2. Confusion Matrix
# -----------------------

cm = confusion_matrix(labels, preds)
plt.figure(figsize=(8, 6))
disp = ConfusionMatrixDisplay(cm, display_labels=classes)
disp.plot(cmap=plt.cm.Blues, values_format='d')
plt.title(f'Confusion Matrix\nAccuracy: {accuracy*100:.2f}%')
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, 'confusion_matrix_resnet18.png'), dpi=300, bbox_inches='tight')
plt.show()
print(f"✓ Confusion matrix saved to: {SAVE_DIR}/confusion_matrix_resnet18.png")

# -----------------------
# 3. ROC-AUC Curves
# -----------------------

plt.figure(figsize=(8, 7))

if num_classes == 2:
    # Binary classification
    fpr, tpr, _ = roc_curve(labels, probs[:, 1])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'ResNet-18 (AUC = {roc_auc:.4f})', linewidth=2)
    
    if baseline_model is not None:
        _, _, baseline_probs = get_predictions(baseline_model, test_loader)
        fpr_b, tpr_b, _ = roc_curve(labels, baseline_probs[:, 1])
        roc_auc_b = auc(fpr_b, tpr_b)
        plt.plot(fpr_b, tpr_b, label=f'Baseline (AUC = {roc_auc_b:.4f})', linewidth=2, linestyle='--')
else:
    # Multi-class classification
    y_true_bin = label_binarize(labels, classes=list(range(num_classes)))
    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], probs[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'{classes[i]} (AUC = {roc_auc:.4f})')

plt.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=1)
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curves - ResNet-18', fontsize=14)
plt.legend(loc='lower right', fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, 'roc_curves_resnet18.png'), dpi=300, bbox_inches='tight')
plt.show()
print(f"✓ ROC curves saved to: {SAVE_DIR}/roc_curves_resnet18.png")

# -----------------------
# 4. Bootstrap 95% Confidence Intervals (Overall Metrics)
# -----------------------

def bootstrap_metrics(labels, preds, n_iterations=1000):
    """Calculate bootstrap confidence intervals for overall metrics"""
    n = len(labels)
    metrics = {'accuracy': [], 'precision': [], 'recall': [], 'f1': []}
    
    np.random.seed(SEED)
    for _ in range(n_iterations):
        idx = np.random.choice(n, n, replace=True)
        y_true = labels[idx]
        y_pred = preds[idx]
        
        metrics['accuracy'].append(accuracy_score(y_true, y_pred))
        metrics['precision'].append(precision_score(y_true, y_pred, average='weighted', zero_division=0))
        metrics['recall'].append(recall_score(y_true, y_pred, average='weighted', zero_division=0))
        metrics['f1'].append(f1_score(y_true, y_pred, average='weighted', zero_division=0))
    
    ci = {}
    for metric_name, values in metrics.items():
        ci[metric_name] = np.percentile(values, [2.5, 97.5])
    
    return ci

print("\n" + "="*60)
print("📊 BOOTSTRAP CONFIDENCE INTERVALS (95%) - OVERALL METRICS")
print("="*60)
print(f"Number of bootstrap iterations: {NUM_BOOTSTRAP}")
print("-"*60)

ci_proposed = bootstrap_metrics(labels, preds, NUM_BOOTSTRAP)

# Create dictionary with mean values
mean_values = {
    'accuracy': accuracy,
    'precision': precision,
    'recall': recall,
    'f1': f1
}

for metric, (lower, upper) in ci_proposed.items():
    mean_val = mean_values[metric]
    print(f"{metric.capitalize():12s}: {mean_val:.4f}  [95% CI: {lower:.4f} - {upper:.4f}]")

print("="*60)

# -----------------------
# 4b. Bootstrap 95% Confidence Intervals (Per-Class Metrics)
# -----------------------

def bootstrap_per_class_metrics(labels, preds, num_classes, n_iterations=1000):
    """Calculate bootstrap confidence intervals for per-class metrics"""
    n = len(labels)
    per_class_ci = {}
    
    np.random.seed(SEED)
    
    for class_idx in range(num_classes):
        precision_vals = []
        recall_vals = []
        f1_vals = []
        
        for _ in range(n_iterations):
            idx = np.random.choice(n, n, replace=True)
            y_true = labels[idx]
            y_pred = preds[idx]
            
            # For this class
            tp = np.sum((y_pred == class_idx) & (y_true == class_idx))
            fp = np.sum((y_pred == class_idx) & (y_true != class_idx))
            fn = np.sum((y_pred != class_idx) & (y_true == class_idx))
            
            precision_i = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall_i = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1_i = 2 * precision_i * recall_i / (precision_i + recall_i) if (precision_i + recall_i) > 0 else 0
            
            precision_vals.append(precision_i)
            recall_vals.append(recall_i)
            f1_vals.append(f1_i)
        
        per_class_ci[class_idx] = {
            'precision': np.percentile(precision_vals, [2.5, 97.5]),
            'recall': np.percentile(recall_vals, [2.5, 97.5]),
            'f1': np.percentile(f1_vals, [2.5, 97.5])
        }
    
    return per_class_ci

print("\n" + "="*60)
print("📊 BOOTSTRAP CONFIDENCE INTERVALS (95%) - PER-CLASS METRICS")
print("="*60)
print(f"Number of bootstrap iterations: {NUM_BOOTSTRAP}")
print("-"*60)

# Calculate per-class CIs
per_class_ci = bootstrap_per_class_metrics(labels, preds, num_classes, NUM_BOOTSTRAP)

# Display per-class metrics with CIs
per_class_metrics = {}
for i, class_name in enumerate(classes):
    # Calculate actual metrics
    tp = np.sum((preds == i) & (labels == i))
    fp = np.sum((preds == i) & (labels != i))
    fn = np.sum((preds != i) & (labels == i))
    
    precision_i = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall_i = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_i = 2 * precision_i * recall_i / (precision_i + recall_i) if (precision_i + recall_i) > 0 else 0
    
    per_class_metrics[class_name] = {
        'precision': precision_i,
        'recall': recall_i,
        'f1': f1_i,
        'support': np.sum(labels == i)
    }
    
    print(f"\n{class_name}:")
    print(f"  Precision: {precision_i:.4f}  [95% CI: {per_class_ci[i]['precision'][0]:.4f} - {per_class_ci[i]['precision'][1]:.4f}]")
    print(f"  Recall:    {recall_i:.4f}  [95% CI: {per_class_ci[i]['recall'][0]:.4f} - {per_class_ci[i]['recall'][1]:.4f}]")
    print(f"  F1-Score:  {f1_i:.4f}  [95% CI: {per_class_ci[i]['f1'][0]:.4f} - {per_class_ci[i]['f1'][1]:.4f}]")
    print(f"  Support:   {per_class_metrics[class_name]['support']}")

print("="*60)

# -----------------------
# 5. McNemar Test (Proposed vs Baseline)
# -----------------------

if baseline_model is not None:
    print("\n" + "="*60)
    print("📊 MCNEMAR'S TEST (Proposed vs Baseline)")
    print("="*60)
    
    # Create contingency table
    both_correct = np.sum((preds == labels) & (baseline_preds == labels))
    proposed_correct_baseline_wrong = np.sum((preds == labels) & (baseline_preds != labels))
    proposed_wrong_baseline_correct = np.sum((preds != labels) & (baseline_preds == labels))
    both_wrong = np.sum((preds != labels) & (baseline_preds != labels))
    
    contingency_table = np.array([
        [both_correct, proposed_correct_baseline_wrong],
        [proposed_wrong_baseline_correct, both_wrong]
    ])
    
    print("\nContingency Table:")
    print("                  Baseline Correct  Baseline Wrong")
    print(f"Proposed Correct      {both_correct:>6}         {proposed_correct_baseline_wrong:>6}")
    print(f"Proposed Wrong        {proposed_wrong_baseline_correct:>6}         {both_wrong:>6}")
    
    # Perform McNemar test
    result = mcnemar(contingency_table, exact=True, correction=True)
    
    print(f"\nMcNemar's Test Results:")
    print(f"  Statistic: {result.statistic:.4f}")
    print(f"  P-value:   {result.pvalue:.6f}")
    
    if result.pvalue < 0.05:
        print(f"\n✅ Significant difference between models (p < 0.05)")
        if proposed_correct_baseline_wrong > proposed_wrong_baseline_correct:
            print(f"   Proposed model performs BETTER than baseline")
        else:
            print(f"   Proposed model performs WORSE than baseline")
    else:
        print(f"\n❌ No significant difference between models (p >= 0.05)")
    
    # Calculate improvement
    baseline_acc = accuracy_score(labels, baseline_preds)
    improvement = (accuracy - baseline_acc) * 100
    print(f"\nAccuracy improvement: {improvement:+.2f}%")
    print("="*60)

# -----------------------
# 6. Misclassification Analysis
# -----------------------

misclassified_idx = np.where(preds != labels)[0]
if len(misclassified_idx) > 0:
    print(f"\n🔍 MISCLASSIFICATION ANALYSIS ({len(misclassified_idx)} misclassified samples)")
    print("="*60)
    
    # Show all misclassifications
    print(f"\nAll {len(misclassified_idx)} misclassifications:")
    print("Sample  True Label        Predicted Label   Confidence")
    print("-"*60)
    
    for idx in misclassified_idx:
        true_label = classes[labels[idx]]
        pred_label = classes[preds[idx]]
        confidence = np.max(probs[idx])
        print(f"{idx:6d}  {true_label:15s}  {pred_label:15s}  {confidence:.4f}")
    
    # Confidence distribution for misclassified vs correct
    correct_conf = np.max(probs[preds == labels], axis=1)
    misclass_conf = np.max(probs[misclassified_idx], axis=1)
    
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.hist(correct_conf, bins=20, alpha=0.7, label='Correct', color='green')
    plt.hist(misclass_conf, bins=20, alpha=0.7, label='Misclassified', color='red')
    plt.xlabel('Confidence Score')
    plt.ylabel('Count')
    plt.title('Confidence Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.boxplot([correct_conf, misclass_conf], labels=['Correct', 'Misclassified'])
    plt.ylabel('Confidence Score')
    plt.title('Confidence Box Plot')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR, 'confidence_analysis_resnet18.png'), dpi=300, bbox_inches='tight')
    plt.show()
    print(f"\n✓ Confidence analysis saved to: {SAVE_DIR}/confidence_analysis_resnet18.png")
else:
    print(f"\n🎉 Perfect! No misclassifications found!")

# -----------------------
# 7. Summary Statistics
# -----------------------

print("\n" + "="*60)
print("📊 SUMMARY STATISTICS")
print("="*60)
print(f"Total test samples:      {len(labels)}")
print(f"Correct predictions:     {np.sum(preds == labels)}")
print(f"Incorrect predictions:   {np.sum(preds != labels)}")
print(f"Overall accuracy:        {accuracy*100:.2f}%")
print(f"Average confidence:      {np.mean(np.max(probs, axis=1)):.4f}")
print(f"Minimum confidence:      {np.min(np.max(probs, axis=1)):.4f}")
print(f"Maximum confidence:      {np.max(np.max(probs, axis=1)):.4f}")
print("="*60)

# -----------------------
# 8. Save All Results
# -----------------------

# Create a summary text file
summary_path = os.path.join(SAVE_DIR, 'evaluation_summary_resnet18.txt')
with open(summary_path, 'w') as f:
    f.write("="*60 + "\n")
    f.write("MODEL EVALUATION SUMMARY - ResNet-18\n")
    f.write("="*60 + "\n\n")
    
    f.write(f"Model: ResNet-18 (pretrained)\n")
    f.write(f"Model Path: {MODEL_PATH}\n")
    f.write(f"Test samples: {len(labels)}\n")
    f.write(f"Number of classes: {num_classes}\n")
    f.write(f"Classes: {', '.join(classes)}\n\n")
    
    f.write("PERFORMANCE METRICS:\n")
    f.write(f"  Accuracy:  {accuracy:.4f}\n")
    f.write(f"  Precision: {precision:.4f}\n")
    f.write(f"  Recall:    {recall:.4f}\n")
    f.write(f"  F1-Score:  {f1:.4f}\n\n")
    
    f.write("BOOTSTRAP 95% CONFIDENCE INTERVALS - OVERALL METRICS:\n")
    for metric, (lower, upper) in ci_proposed.items():
        f.write(f"  {metric.capitalize():12s}: [{lower:.4f} - {upper:.4f}]\n")
    
    f.write("\nBOOTSTRAP 95% CONFIDENCE INTERVALS - PER-CLASS METRICS:\n")
    for i, class_name in enumerate(classes):
        f.write(f"\n  {class_name}:\n")
        f.write(f"    Precision: {per_class_metrics[class_name]['precision']:.4f}  [95% CI: {per_class_ci[i]['precision'][0]:.4f} - {per_class_ci[i]['precision'][1]:.4f}]\n")
        f.write(f"    Recall:    {per_class_metrics[class_name]['recall']:.4f}  [95% CI: {per_class_ci[i]['recall'][0]:.4f} - {per_class_ci[i]['recall'][1]:.4f}]\n")
        f.write(f"    F1-Score:  {per_class_metrics[class_name]['f1']:.4f}  [95% CI: {per_class_ci[i]['f1'][0]:.4f} - {per_class_ci[i]['f1'][1]:.4f}]\n")
        f.write(f"    Support:   {per_class_metrics[class_name]['support']}\n")
    
    if baseline_model is not None:
        f.write("\nMCNEMAR'S TEST RESULTS:\n")
        f.write(f"  Statistic: {result.statistic:.4f}\n")
        f.write(f"  P-value:   {result.pvalue:.6f}\n")
        f.write(f"  Significant difference: {'Yes' if result.pvalue < 0.05 else 'No'}\n")
        f.write(f"  Accuracy improvement: {improvement:+.2f}%\n")
    
    f.write("\nPER-CLASS METRICS:\n")
    for class_name, metrics in per_class_metrics.items():
        f.write(f"\n  {class_name}:\n")
        f.write(f"    Precision: {metrics['precision']:.4f}\n")
        f.write(f"    Recall:    {metrics['recall']:.4f}\n")
        f.write(f"    F1-Score:  {metrics['f1']:.4f}\n")
        f.write(f"    Support:   {metrics['support']}\n")
    
    f.write("\nMISCLASSIFICATIONS:\n")
    if len(misclassified_idx) > 0:
        f.write(f"  Total misclassified: {len(misclassified_idx)}\n")
        f.write("  Sample  True Label  Predicted Label  Confidence\n")
        for idx in misclassified_idx:
            true_label = classes[labels[idx]]
            pred_label = classes[preds[idx]]
            confidence = np.max(probs[idx])
            f.write(f"  {idx:6d}  {true_label:10s}  {pred_label:12s}  {confidence:.4f}\n")
    else:
        f.write("  No misclassifications!\n")

print(f"\n✅ All results saved to: {summary_path}")
print("\n🎉 Evaluation complete!")

# -----------------------
# Bonus: Visual Summary Dashboard
# -----------------------

fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# Plot 1: Confusion Matrix
ax1 = axes[0, 0]
disp = ConfusionMatrixDisplay(cm, display_labels=classes)
disp.plot(ax=ax1, cmap=plt.cm.Blues, values_format='d')
ax1.set_title('Confusion Matrix', fontsize=14)

# Plot 2: ROC Curves
ax2 = axes[0, 1]
if num_classes == 2:
    fpr, tpr, _ = roc_curve(labels, probs[:, 1])
    roc_auc = auc(fpr, tpr)
    ax2.plot(fpr, tpr, label=f'ResNet-18 (AUC={roc_auc:.4f})', linewidth=2)
    if baseline_model is not None:
        _, _, baseline_probs = get_predictions(baseline_model, test_loader)
        fpr_b, tpr_b, _ = roc_curve(labels, baseline_probs[:, 1])
        roc_auc_b = auc(fpr_b, tpr_b)
        ax2.plot(fpr_b, tpr_b, label=f'Baseline (AUC={roc_auc_b:.4f})', linewidth=2, linestyle='--')
else:
    y_true_bin = label_binarize(labels, classes=list(range(num_classes)))
    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], probs[:, i])
        roc_auc = auc(fpr, tpr)
        ax2.plot(fpr, tpr, label=f'{classes[i]} (AUC={roc_auc:.4f})')
ax2.plot([0, 1], [0, 1], 'k--', label='Random')
ax2.set_xlabel('False Positive Rate', fontsize=12)
ax2.set_ylabel('True Positive Rate', fontsize=12)
ax2.set_title('ROC Curves', fontsize=14)
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)

# Plot 3: Bar chart of metrics with CIs
ax3 = axes[1, 0]
metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
metrics_values = [accuracy, precision, recall, f1]
ci_lower = [ci_proposed['accuracy'][0], ci_proposed['precision'][0], 
            ci_proposed['recall'][0], ci_proposed['f1'][0]]
ci_upper = [ci_proposed['accuracy'][1], ci_proposed['precision'][1], 
            ci_proposed['recall'][1], ci_proposed['f1'][1]]

bars = ax3.bar(metrics_names, metrics_values, color=['#2E86AB', '#A23B72', '#F18F01', '#C73E1D'])
ax3.set_ylim([0, 1])
ax3.set_ylabel('Score', fontsize=12)
ax3.set_title('Performance Metrics with 95% CI', fontsize=14)
ax3.grid(True, alpha=0.3, axis='y')

# Add error bars for CIs
ax3.errorbar(metrics_names, metrics_values, 
             yerr=[[metrics_values[i] - ci_lower[i] for i in range(4)], 
                   [ci_upper[i] - metrics_values[i] for i in range(4)]],
             fmt='none', color='black', capsize=5, capthick=2)

# Add value labels on bars
for bar, value in zip(bars, metrics_values):
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height + 0.02,
             f'{value:.4f}', ha='center', va='bottom', fontsize=10)

# Plot 4: Per-class F1 scores with CIs
ax4 = axes[1, 1]
class_names = list(per_class_metrics.keys())
f1_scores = [per_class_metrics[cls]['f1'] for cls in class_names]
supports = [per_class_metrics[cls]['support'] for cls in class_names]
ci_lower_f1 = [per_class_ci[i]['f1'][0] for i in range(num_classes)]
ci_upper_f1 = [per_class_ci[i]['f1'][1] for i in range(num_classes)]

colors = ['#2E86AB', '#A23B72'] if len(class_names) == 2 else None
bars = ax4.bar(class_names, f1_scores, color=colors)
ax4.set_ylim([0, 1])
ax4.set_ylabel('F1-Score', fontsize=12)
ax4.set_title('Per-Class F1-Scores with 95% CI', fontsize=14)
ax4.grid(True, alpha=0.3, axis='y')

# Add error bars for CIs
ax4.errorbar(class_names, f1_scores, 
             yerr=[[f1_scores[i] - ci_lower_f1[i] for i in range(num_classes)], 
                   [ci_upper_f1[i] - f1_scores[i] for i in range(num_classes)]],
             fmt='none', color='black', capsize=5, capthick=2)

# Add value labels
for bar, score, support in zip(bars, f1_scores, supports):
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height + 0.02,
             f'{score:.4f}\n(n={support})', ha='center', va='bottom', fontsize=9)

plt.suptitle('Model Evaluation Dashboard - ResNet-18 (Kidney)', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR, 'evaluation_dashboard_resnet18.png'), dpi=300, bbox_inches='tight')
plt.show()
print(f"✓ Evaluation dashboard saved to: {SAVE_DIR}/evaluation_dashboard_resnet18.png")

# -----------------------
# Final Check
# -----------------------
print("\n" + "="*60)
print("✅ ALL EVALUATIONS COMPLETED SUCCESSFULLY!")
print("="*60)
print(f"\n📁 Results saved in: {SAVE_DIR}")
print("   - confusion_matrix_resnet18.png")
print("   - roc_curves_resnet18.png")
print("   - confidence_analysis_resnet18.png (if misclassifications exist)")
print("   - evaluation_dashboard_resnet18.png (with CIs shown)")
print("   - evaluation_summary_resnet18.txt (contains all metrics with CIs)")
print("="*60)