import os
import numpy as np
import cv2
import pandas as pd


# =========================
# CONFIG  — UPDATE YOUR PATHS HERE
# =========================


# Intra-Observer 1 (Week1 vs Week4)
INTRA1_WK1 = r"D:\Dataaa\30_Kidney_stone_masks_OBS_1_wK_1"
INTRA1_WK4 = r"D:\Dataaa\30_Kidney_stone_masks_OBS_1_wK_4"


# Intra-Observer 2 (Week1 vs Week4)
INTRA2_WK1 = r"D:\Dataaa\30_Kidney_stone_masks_OBS_2_wK_1"
INTRA2_WK4 = r"D:\Dataaa\30_Kidney_stone_masks_OBS_2_wK_4"


# Inter-Observer (R1 vs R2 at Week1)
INTER_R1 = r"D:\Dataaa\30_Kidney_stone_masks_OBS_1_wK_1"
INTER_R2 = r"D:\Dataaa\30_Kidney_stone_masks_OBS_2_wK_1"


# Result output folder
RESULTS_DIR = r"D:\Dataaa\Dice_Results_Bladder_Stone"
os.makedirs(RESULTS_DIR, exist_ok=True)


# MULTI-CLASS MAP
CLASS_MAP = {
    1: "Kidney_Stone",
    2: "Bladder_Stone",
    3: "Ureter_Stone"
}


# =========================
# Dice Function
# =========================
def dice_score(m1, m2):
    intersection = np.sum((m1 > 0) & (m2 > 0))
    total = np.sum(m1 > 0) + np.sum(m2 > 0)
    if total == 0:
        return 1.0
    return (2 * intersection) / total




# =========================
# Comparison Function
# =========================
def compare_masks(dir1, dir2, name="Comparison"):


    save_dir = os.path.join(RESULTS_DIR, name)
    os.makedirs(save_dir, exist_ok=True)


    results = []


    for f in sorted(os.listdir(dir1)):
        p1 = os.path.join(dir1, f)
        p2 = os.path.join(dir2, f)


        if not os.path.exists(p2):
            print("[SKIP] Missing:", f)
            continue


        m1 = cv2.imread(p1, cv2.IMREAD_GRAYSCALE)
        m2 = cv2.imread(p2, cv2.IMREAD_GRAYSCALE)


        file_result = {"Image": f}
        dice_list = []


        for class_id, class_name in CLASS_MAP.items():
            c1 = (m1 == class_id).astype(np.uint8)
            c2 = (m2 == class_id).astype(np.uint8)


            dice = dice_score(c1, c2)
            file_result[class_name] = dice
            dice_list.append(dice)


        file_result["MeanDice"] = np.mean(dice_list)
        results.append(file_result)


    df = pd.DataFrame(results)


    # Save CSV to folder
    csv_path = os.path.join(save_dir, f"{name}_DiceScores.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nSaved CSV: {csv_path}")


    # Final mean ± SD
    mean_d = df["MeanDice"].mean()
    sd_d = df["MeanDice"].std()


    print(f"{name} Dice = {mean_d:.4f} ± {sd_d:.4f}\n")


    return df, mean_d, sd_d




# =========================
# RUN ALL THREE COMPARISONS
# =========================
print("\n=== Intra-Observer 1 ===")
df_intra1, mean_intra1, sd_intra1 = compare_masks(INTRA1_WK1, INTRA1_WK4, "IntraObserver_1")


print("\n=== Intra-Observer 2 ===")
df_intra2, mean_intra2, sd_intra2 = compare_masks(INTRA2_WK1, INTRA2_WK4, "IntraObserver_2")


print("\n=== Inter-Observer ===")
df_inter, mean_inter, sd_inter = compare_masks(INTER_R1, INTER_R2, "InterObserver")




# =========================
# FINAL REPORT
# =========================
print("\n==================== FINAL REPORT ====================")
print(f"Intra-Observer 1 Dice = {mean_intra1:.4f} ± {sd_intra1:.4f}")
print(f"Intra-Observer 2 Dice = {mean_intra2:.4f} ± {sd_intra2:.4f}")
print(f"Inter-Observer Dice   = {mean_inter:.4f} ± {sd_inter:.4f}")
print("======================================================")



ICC Value code -

# ============================
# Cell 1 — Setup & Clean Load
# ============================


# Optional installs (uncomment if needed)
# !pip install pingouin seaborn matplotlib openpyxl


import os
import numpy as np
import pandas as pd
import pingouin as pg
import seaborn as sns
import matplotlib.pyplot as plt


# -----------------------------------------------------
# CONFIG (Update file paths if needed)
# -----------------------------------------------------
O1_W1_PATH = r"D:\Dataaa\OBS_1_wK_1_Radiomics_fixed.csv"
O1_W4_PATH = r"D:\Dataaa\OBS_1_wK_4_Radiomics_fixed.csv"
O2_W1_PATH = r"D:\Dataaa\OBS_2_wK_1_Radiomics_fixed.csv"
O2_W4_PATH = r"D:\Dataaa\OBS_2_wK_4_Radiomics_fixed.csv"


OUTPUT_DIR = r"./icc_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# -----------------------------------------------------
# LOAD CSVs
# -----------------------------------------------------
df_o1_w1 = pd.read_csv(O1_W1_PATH)
df_o1_w4 = pd.read_csv(O1_W4_PATH)
df_o2_w1 = pd.read_csv(O2_W1_PATH)
df_o2_w4 = pd.read_csv(O2_W4_PATH)


# -----------------------------------------------------
# Detect ID column
# -----------------------------------------------------
id_col = None
for cand in ["Image", "image_id", "Image_ID", "ImageID", "filename", "FileName", "img", "Img"]:
    if cand in df_o1_w1.columns:
        id_col = cand
        break


if id_col is None:
    raise ValueError("❌ Image ID column not found. Please rename to 'Image'.")


# -----------------------------------------------------
# Remove unwanted columns
# -----------------------------------------------------
REMOVE_COLS = ["ClassID", "ClassName", "RegionID"]


for df in [df_o1_w1, df_o1_w4, df_o2_w1, df_o2_w4]:
    for col in REMOVE_COLS:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)


# -----------------------------------------------------
# Find common image IDs and align all 4 datasets
# -----------------------------------------------------
common_ids = sorted(
    set(df_o1_w1[id_col]) &
    set(df_o1_w4[id_col]) &
    set(df_o2_w1[id_col]) &
    set(df_o2_w4[id_col])
)


if len(common_ids) == 0:
    raise ValueError("❌ No common images in 4 CSV files.")


df_o1_w1 = df_o1_w1.set_index(id_col).loc[common_ids].reset_index()
df_o1_w4 = df_o1_w4.set_index(id_col).loc[common_ids].reset_index()
df_o2_w1 = df_o2_w1.set_index(id_col).loc[common_ids].reset_index()
df_o2_w4 = df_o2_w4.set_index(id_col).loc[common_ids].reset_index()


print("✅ Loaded CSVs. Number of common subjects:", len(common_ids))


# -----------------------------------------------------
# Keep only numeric radiomic features
# -----------------------------------------------------
def extract_numeric(df):
    return df.drop(columns=[id_col]).select_dtypes(include=[np.number])


F1 = extract_numeric(df_o1_w1)
F2 = extract_numeric(df_o1_w4)
F3 = extract_numeric(df_o2_w1)
F4 = extract_numeric(df_o2_w4)


print("🔢 Total radiomic features:", F1.shape[1])
print("📌 Feature sample:", list(F1.columns)[:15], "...")


# Cell 2: Compute ICCs and save results
# This computes ICC2 (Two-way random, absolute agreement) and saves a CSV of ICCs per feature.


# list of features to compute (exclude id_col)
features = [c for c in df_o1_w1.columns if c != id_col]


def compute_icc_for_feature(values_dict):
    """
    values_dict: dict of {rater_name: numpy_array_of_values}
    returns DataFrame (pingouin intraclass_corr result)
    """
    # build wide dataframe with subject index
    df_wide = pd.DataFrame({"subject": np.arange(len(next(iter(values_dict.values()))))})
    for rname, arr in values_dict.items():
        df_wide[rname] = arr
    # melt to long format
    df_long = df_wide.melt(id_vars="subject", var_name="rater", value_name="score")
    icc_df = pg.intraclass_corr(data=df_long, targets="subject", raters="rater", ratings="score")
    return icc_df


# containers for ICC results
icc_rows = []


for feat in features:
    # ensure numeric and handle NaNs
    a = pd.to_numeric(df_o1_w1[feat], errors="coerce").fillna(0).values
    b = pd.to_numeric(df_o1_w4[feat], errors="coerce").fillna(0).values
    c = pd.to_numeric(df_o2_w1[feat], errors="coerce").fillna(0).values
    d = pd.to_numeric(df_o2_w4[feat], errors="coerce").fillna(0).values


    # Intra observer 1: O1_W1 vs O1_W4
    icc_o1 = compute_icc_for_feature({"O1_W1": a, "O1_W4": b})
    # Intra observer 2: O2_W1 vs O2_W4
    icc_o2 = compute_icc_for_feature({"O2_W1": c, "O2_W4": d})
    # Inter observer week1: O1_W1 vs O2_W1
    icc_iw1 = compute_icc_for_feature({"O1_W1": a, "O2_W1": c})
    # Inter observer week4: O1_W4 vs O2_W4
    icc_iw4 = compute_icc_for_feature({"O1_W4": b, "O2_W4": d})
    # Full (all 4 repeats)
    icc_full = compute_icc_for_feature({"O1_W1": a, "O1_W4": b, "O2_W1": c, "O2_W4": d})


    # pick ICC2 (commonly used). If missing, fallback to first row.
    def pick_icc(df_icc):
        row = df_icc[df_icc['Type'].str.contains("ICC2", na=False)]
        if row.shape[0]==0:
            return df_icc.iloc[0]["ICC"]
        return row.iloc[0]["ICC"]


    icc_rows.append({
        "feature": feat,
        "ICC_intra_O1": pick_icc(icc_o1),
        "ICC_intra_O2": pick_icc(icc_o2),
        "ICC_inter_W1": pick_icc(icc_iw1),
        "ICC_inter_W4": pick_icc(icc_iw4),
        "ICC_full": pick_icc(icc_full)
    })


icc_df = pd.DataFrame(icc_rows).set_index("feature")
icc_csv_path = os.path.join(OUTPUT_DIR, "icc_per_feature.csv")
icc_df.to_csv(icc_csv_path)
print("Saved ICC per feature to:", icc_csv_path)


# summary statistics (mean ± sd) for each comparison across features
summary = icc_df.agg(["mean","std"]).T
summary["mean_std"] = summary["mean"].map(lambda v: f"{v:.3f}") + " ± " + summary["std"].map(lambda v: f"{v:.3f}")
summary_path = os.path.join(OUTPUT_DIR, "icc_summary_mean_std.csv")
summary.to_csv(summary_path)
print("Saved summary mean±sd to:", summary_path)
print("\nSummary (mean ± SD) across features:\n", summary["mean_std"])
