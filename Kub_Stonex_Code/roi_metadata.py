import os
import cv2
import json
import numpy as np
import pandas as pd


# ---------------- CONFIG ----------------
JSON_FILE = r"D:\Main Dataset\Test\Ureteric Test.json"
IMAGE_FOLDER = r"D:\Main Dataset\Test\ureteric_stone"
SAVE_ROI_FOLDER = r"D:\Main Dataset\Test\ureteric_stone_roi_output"
CSV_PATH = r"D:\Main Dataset\Test\ureteric_stone_roi_metadata.csv"


MARGIN = 15
DOWNSCALE = 0.40          # lower → softer edges
THRESH = 160              # threshold for cleaning edges


os.makedirs(SAVE_ROI_FOLDER, exist_ok=True)


records = []


# LOAD VIA JSON
with open(JSON_FILE, 'r') as f:
    data = json.load(f)


# LOOP THROUGH ALL IMAGES IN JSON
for img_name, item in data.items():


    img_path = os.path.join(IMAGE_FOLDER, img_name)


    if not os.path.exists(img_path):
        print(f"[WARNING] Image not found: {img_path}")
        continue


    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    H, W = img.shape


    regions = item.get("regions", {})
    obj_id = 0


    for region_id, region in regions.items():


        shape = region["shape_attributes"]


        if shape["name"] != "polygon":
            continue


        xs = np.array(shape["all_points_x"], dtype=np.int32)
        ys = np.array(shape["all_points_y"], dtype=np.int32)


        # ---------------------------
        #   SOFT MASK (NO BLUR)
        #   Downsample → Rasterize → Upsample
        # ---------------------------
       
        small_H = int(H * DOWNSCALE)
        small_W = int(W * DOWNSCALE)


        # Downscale polygon coordinates
        xs_small = (xs * DOWNSCALE).astype(np.int32)
        ys_small = (ys * DOWNSCALE).astype(np.int32)


        # create small canvas
        small_mask = np.zeros((small_H, small_W), dtype=np.uint8)


        # fill polygon on small mask
        pts_small = np.stack([xs_small, ys_small], axis=1)
        cv2.fillPoly(small_mask, [pts_small], 255)


        # Upscale → natural soft/unsharp edges
        mask = cv2.resize(small_mask, (W, H), interpolation=cv2.INTER_LINEAR)


        # Final threshold to get binary soft edges
        _, mask = cv2.threshold(mask, THRESH, 255, cv2.THRESH_BINARY)


        # ---------------------------


        # --- BBOX with margin ---
        x_min = max(0, xs.min() - MARGIN)
        x_max = min(W, xs.max() + MARGIN)
        y_min = max(0, ys.min() - MARGIN)
        y_max = min(H, ys.max() + MARGIN)


        # --- Crop ---
        roi_img = img[y_min:y_max, x_min:x_max]
        roi_mask = mask[y_min:y_max, x_min:x_max]


        obj_id += 1


        base = os.path.splitext(img_name)[0]
        roi_img_name = f"{base}_stone_obj{obj_id}_m{MARGIN}.png"
        roi_mask_name = f"{base}_stone_obj{obj_id}_m{MARGIN}_mask.png"


        cv2.imwrite(os.path.join(SAVE_ROI_FOLDER, roi_img_name), roi_img)
        cv2.imwrite(os.path.join(SAVE_ROI_FOLDER, roi_mask_name), roi_mask)


        records.append({
            "Image": img_name,
            "ObjID": obj_id,
            "ROI_File": roi_img_name,
            "ROI_Mask_File": roi_mask_name,
            "BBox_MinX": int(xs.min()),
            "BBox_MinY": int(ys.min()),
            "BBox_MaxX": int(xs.max()),
            "BBox_MaxY": int(ys.max()),
            "Margin": MARGIN,
            "ROI_MinX": int(x_min),
            "ROI_MinY": int(y_min),
            "ROI_MaxX": int(x_max),
            "ROI_MaxY": int(y_max),
            "ROI_Width": int(x_max - x_min),
            "ROI_Height": int(y_max - y_min)
        })


# SAVE CSV
df = pd.DataFrame(records)
df.to_csv(CSV_PATH, index=False)


print("✔ DONE!")
print("ROI saved to:", SAVE_ROI_FOLDER)
print("CSV saved to:", CSV_PATH)