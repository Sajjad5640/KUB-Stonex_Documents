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
