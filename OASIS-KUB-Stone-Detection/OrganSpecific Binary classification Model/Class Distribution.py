import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ------------------------------------------------------------
# ✅ TRAIN AND TEST DATASET PATHS
# ------------------------------------------------------------
train_dirs = {
    "Kidney":  "/kaggle/input/checkedyolocrop/Kideny Classification1/Kideny Classification1/Train",
    "Bladder": "/kaggle/input/checkedyolocrop/Bladder Classification1/Bladder Classification1/Train_Bladder",
    "Ureter":  "/kaggle/input/ureterbig/ureterupdate/Train",
}

test_dirs = {
    "Kidney":  "/kaggle/input/checkedyolocrop/Kideny Classification1/Kideny Classification1/Test",
    "Bladder": "/kaggle/input/checkedyolocrop/Bladder Classification1/Bladder Classification1/Test_Bladder",
    "Ureter":  "/kaggle/input/ureterbig/ureterupdate/Test",
}

records = []

# ------------------------------------------------------------
# ✅ COUNT IMAGES IN TRAIN SET
# ------------------------------------------------------------
for organ, train_dir in train_dirs.items():
    for cls in os.listdir(train_dir):
        cls_path = os.path.join(train_dir, cls)

        if not os.path.isdir(cls_path):
            continue

        images = [f for f in os.listdir(cls_path)
                  if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

        records.append({
            "Organ": organ,
            "Class": cls,
            "Split": "Train",
            "Image_Count": len(images)
        })

# ------------------------------------------------------------
# ✅ COUNT IMAGES IN TEST SET
# ------------------------------------------------------------
for organ, test_dir in test_dirs.items():
    if not os.path.exists(test_dir):
        print(f"⚠️ Test directory not found: {test_dir}")
        continue
        
    for cls in os.listdir(test_dir):
        cls_path = os.path.join(test_dir, cls)

        if not os.path.isdir(cls_path):
            continue

        images = [f for f in os.listdir(cls_path)
                  if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

        records.append({
            "Organ": organ,
            "Class": cls,
            "Split": "Test",
            "Image_Count": len(images)
        })

# ------------------------------------------------------------
# ✅ CREATE DATAFRAME
# ------------------------------------------------------------
df = pd.DataFrame(records)
print("\n📊 DATA DISTRIBUTION (TRAIN + TEST):\n")
print(df)

# ------------------------------------------------------------
# ✅ PIVOT TABLE TO SHOW TRAIN/TEST PER CLASS
# ------------------------------------------------------------
pivot_df = df.pivot_table(
    index=["Organ", "Class"],
    columns="Split", 
    values="Image_Count", 
    fill_value=0
)
print("\n📊 PIVOT TABLE (Train vs Test per Class):\n")
print(pivot_df)

# ------------------------------------------------------------
# ✅ BAR PLOT 1: Train vs Test side by side for each class
# ------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 6))

# Get unique class labels
class_labels = [f"{row['Organ']} - {row['Class']}" for _, row in pivot_df.reset_index().iterrows()]
x = np.arange(len(class_labels))
width = 0.35

train_counts = pivot_df['Train'].values if 'Train' in pivot_df.columns else np.zeros(len(class_labels))
test_counts = pivot_df['Test'].values if 'Test' in pivot_df.columns else np.zeros(len(class_labels))

bars1 = ax.bar(x - width/2, train_counts, width, label='Train', color='steelblue')
bars2 = ax.bar(x + width/2, test_counts, width, label='Test', color='darkorange')

ax.set_xlabel('Class')
ax.set_ylabel('Number of Images')
ax.set_title('Train vs Test Distribution per Class')
ax.set_xticks(x)
ax.set_xticklabels(class_labels, rotation=45, ha='right')
ax.legend()
ax.grid(True, alpha=0.3)

# Add value labels on bars
for bar in bars1:
    height = bar.get_height()
    if height > 0:
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}', ha='center', va='bottom')
for bar in bars2:
    height = bar.get_height()
    if height > 0:
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}', ha='center', va='bottom')

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# ✅ BAR PLOT 2: Organ-wise Train vs Test (stacked or grouped)
# ------------------------------------------------------------
organ_summary = df.groupby(['Organ', 'Split'])['Image_Count'].sum().reset_index()

fig, ax = plt.subplots(figsize=(10, 6))
organ_names = organ_summary['Organ'].unique()
x = np.arange(len(organ_names))
width = 0.35

train_organ = organ_summary[organ_summary['Split'] == 'Train']['Image_Count'].values
test_organ = organ_summary[organ_summary['Split'] == 'Test']['Image_Count'].values

bars1 = ax.bar(x - width/2, train_organ, width, label='Train', color='steelblue')
bars2 = ax.bar(x + width/2, test_organ, width, label='Test', color='darkorange')

ax.set_xlabel('Organ')
ax.set_ylabel('Total Number of Images')
ax.set_title('Train vs Test Distribution per Organ')
ax.set_xticks(x)
ax.set_xticklabels(organ_names)
ax.legend()
ax.grid(True, alpha=0.3)

# Add value labels
for bar in bars1:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{int(height)}', ha='center', va='bottom')
for bar in bars2:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{int(height)}', ha='center', va='bottom')

plt.tight_layout()
plt.show()

# ------------------------------------------------------------
# ✅ SUMMARY STATISTICS
# ------------------------------------------------------------
print("\n📊 SUMMARY STATISTICS:\n")
total_train = df[df['Split'] == 'Train']['Image_Count'].sum()
total_test = df[df['Split'] == 'Test']['Image_Count'].sum()
total_images = total_train + total_test

print(f"Total Training Images: {total_train}")
print(f"Total Testing Images: {total_test}")
print(f"Total Images: {total_images}")
print(f"Train-Test Split Ratio: {total_train/total_images:.2%} / {total_test/total_images:.2%}")