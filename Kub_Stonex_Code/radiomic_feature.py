import os
import cv2
import numpy as np
import pandas as pd
from skimage.measure import regionprops, label
from skimage.feature import graycomatrix, graycoprops
from scipy.stats import skew, kurtosis
import pywt


# ========== CONFIG ==========
MASK_FOLDER = r"D:\Dataaa\30_Kidney_stone_masks_OBS_2_wK_4"
ORIG_FOLDER = r"D:\Dataaa\30_Kidney_stone"
OUTPUT_CSV = r"D:\Dataaa\OBS_2_wK_4_Radiomics_fixed.csv"


# map integer mask ids -> names (adjust if needed)
CLASS_MAP = {
    1: "Kidney Stone",
    2: "Bladder Stone",
    3: "Ureter Stone"
}


# ========== HELPERS ==========


def safe_ptp(arr):
    return float(np.ptp(arr)) if arr.size else 0.0


def ensure_mask_values(mask):
    """Convert common encodings to small integer labels.
       If mask only has {0,255} assume object class 1 (Kidney).
    """
    vals = np.unique(mask)
    vals_set = set(vals.tolist())
    if vals_set == {0, 255}:
        mask = (mask == 255).astype(np.uint8) * 1
    # if mask contains other values assume already labelled
    return mask


def quantize_image(img, levels=16):
    """Quantize 0-255 image into `levels` bins (0..levels-1)."""
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)
    bins = np.linspace(0, 256, levels+1)
    q = np.digitize(img, bins) - 1
    q[q == levels] = levels - 1
    return q.astype(np.uint8)


def pad_or_resize_for_small_roi(roi, min_size=32):
    """If ROI too small, resize to min_size x min_size (nearest)."""
    h, w = roi.shape[:2]
    if h >= min_size and w >= min_size:
        return roi
    return cv2.resize(roi, (max(min_size, w), max(min_size, h)), interpolation=cv2.INTER_NEAREST)


def compute_glrlm_features_from_quantized(roi_q):
    """
    Compute a simple GLRLM across 4 directions on a quantized ROI (values 0..L-1).
    Returns SRE, LRE, GLNU, RLNU (sensible, non-zero for many inputs).
    """
    if roi_q.size == 0:
        return 0.0, 0.0, 0.0, 0.0


    L = int(roi_q.max()) + 1
    max_run = max(roi_q.shape)
    glrlm = np.zeros((L, max_run), dtype=np.float64)


    # directions: (dr,dc)
    directions = [(0,1),(1,0),(1,1),(1,-1)]


    for dr, dc in directions:
        visited = np.zeros_like(roi_q, dtype=bool)
        H, W = roi_q.shape
        for r in range(H):
            for c in range(W):
                if visited[r, c]:
                    continue
                val = roi_q[r, c]
                length = 1
                rr, cc = r + dr, c + dc
                # mark starting pixel visited (we'll add subsequent visited as we go)
                visited[r, c] = True
                while 0 <= rr < H and 0 <= cc < W and roi_q[rr, cc] == val:
                    visited[rr, cc] = True
                    length += 1
                    rr += dr
                    cc += dc
                glrlm[val, length-1] += 1.0


    run = np.arange(1, glrlm.shape[1] + 1, dtype=np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        SRE = float(np.sum(glrlm / (run**2 + 1e-6)))
        LRE = float(np.sum(glrlm * (run**2)))
        GLNU = float(np.sum(np.sum(glrlm, axis=1)**2))
        RLNU = float(np.sum(np.sum(glrlm, axis=0)**2))
    return SRE, LRE, GLNU, RLNU


# ========== MAIN per-image extractor ==========
def extract_radiomics(img_path, mask_path):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)


    if img is None or mask is None:
        print("[WARN] missing image or mask:", img_path, mask_path)
        return []


    # if mask has 3 channels -> convert to gray
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)


    # resize mask to match image if needed
    if mask.shape != img.shape:
        mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)


    mask = ensure_mask_values(mask)


    results = []
    # loop per class id
    for class_id, class_name in CLASS_MAP.items():
        class_mask = (mask == class_id).astype(np.uint8)
        if np.sum(class_mask) == 0:
            continue


        labeled = label(class_mask)
        regions = regionprops(labeled, intensity_image=img)


        for ridx, region in enumerate(regions, start=1):
            feat = {}
            feat["Image"] = os.path.basename(img_path)
            feat["ClassID"] = int(class_id)
            feat["ClassName"] = class_name
            feat["RegionID"] = int(ridx)


            # Shape
            feat['Area'] = float(region.area)
            feat['Perimeter'] = float(region.perimeter)
            feat['Eccentricity'] = float(region.eccentricity)
            feat['Solidity'] = float(region.solidity)
            feat['Extent'] = float(region.extent)
            feat['Circularity'] = float(4 * np.pi * region.area / (region.perimeter**2 + 1e-6))
            feat['MajorAxisLength'] = float(region.major_axis_length)
            feat['MinorAxisLength'] = float(region.minor_axis_length)
            feat['EquivalentDiameter'] = float(region.equivalent_diameter)


            # Intensity values inside object
            intensity_patch = region.intensity_image.astype(np.float32)
            mask_patch = region.image.astype(bool)
            roi_vals = intensity_patch[mask_patch]
            if roi_vals.size == 0:
                # fallback zeros
                feat.update({k: 0.0 for k in ['Mean','Std','Skewness','Kurtosis','Min','Max','Median']})
            else:
                feat['Mean'] = float(np.mean(roi_vals))
                feat['Std'] = float(np.std(roi_vals))
                feat['Skewness'] = float(skew(roi_vals)) if roi_vals.size>2 else 0.0
                feat['Kurtosis'] = float(kurtosis(roi_vals)) if roi_vals.size>2 else 0.0
                feat['Min'] = float(np.min(roi_vals))
                feat['Max'] = float(np.max(roi_vals))
                feat['Median'] = float(np.median(roi_vals))


            # prepare ROI patch for texture: bounding box area but zero outside object
            minr, minc, maxr, maxc = region.bbox
            roi_patch = img[minr:maxr, minc:maxc].copy()
            mask_patch_full = (labeled[minr:maxr, minc:maxc] == region.label)
            roi_for_texture = roi_patch.copy()
            roi_for_texture[~mask_patch_full] = 0


            # normalize/quantize for texture
            # ensure some variation: if too-uniform, apply small blur to create tiny variation
            if len(np.unique(roi_for_texture[mask_patch_full])) < 4:
                # gentle blur to introduce micro-variation
                roi_for_texture = cv2.GaussianBlur(roi_for_texture, (3,3), 0)


            # quantize to 16 levels for GLRLM/GLCM
            roi_q = quantize_image(roi_for_texture, levels=16)


            # GLCM: compute on bbox-normalized ROI but only if region area > 4 pixels
            roi_norm = roi_for_texture.astype(np.float32)
            if roi_norm.size and safe_ptp(roi_norm) > 0 and mask_patch_full.sum() >= 4:
                rng = safe_ptp(roi_norm)
                roi_norm_scaled = ((roi_norm - roi_norm.min()) / (rng) * 255).astype(np.uint8)
                try:
                    glcm = graycomatrix(roi_norm_scaled, distances=[1], angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
                                        symmetric=True, normed=True)
                    feat['GLCM_Contrast'] = float(np.mean(graycoprops(glcm, 'contrast')))
                    feat['GLCM_Correlation'] = float(np.mean(graycoprops(glcm, 'correlation')))
                    feat['GLCM_Energy'] = float(np.mean(graycoprops(glcm, 'energy')))
                    feat['GLCM_Homogeneity'] = float(np.mean(graycoprops(glcm, 'homogeneity')))
                except Exception:
                    feat['GLCM_Contrast'] = feat['GLCM_Correlation'] = feat['GLCM_Energy'] = feat['GLCM_Homogeneity'] = 0.0
            else:
                feat['GLCM_Contrast'] = feat['GLCM_Correlation'] = feat['GLCM_Energy'] = feat['GLCM_Homogeneity'] = 0.0


            # GLRLM: use quantized ROI (roi_q). If too small, pad/resize to stabilise
            roi_q_small = roi_q.copy()
            if roi_q_small.shape[0] < 16 or roi_q_small.shape[1] < 16:
                roi_q_small = pad_or_resize_for_small_roi(roi_q_small, min_size=32)
            try:
                SRE, LRE, GLNU, RLNU = compute_glrlm_features_from_quantized(roi_q_small)
                feat['GLRLM_SRE'] = float(SRE)
                feat['GLRLM_LRE'] = float(LRE)
                feat['GLRLM_GLNU'] = float(GLNU)
                feat['GLRLM_RLNU'] = float(RLNU)
            except Exception:
                feat['GLRLM_SRE'] = feat['GLRLM_LRE'] = feat['GLRLM_GLNU'] = feat['GLRLM_RLNU'] = 0.0


            # Wavelet features on roi_norm_scaled (use same bbox area)
            try:
                # use roi_norm_scaled if exists else quantized
                if 'roi_norm_scaled' in locals():
                    wave_roi = roi_norm_scaled
                else:
                    wave_roi = (roi_for_texture - roi_for_texture.min()).astype(np.uint8)
                coeffs = pywt.wavedec2(wave_roi, 'db1', level=2)
                for i, coeff in enumerate(coeffs[1:], start=1):
                    cH, cV, cD = coeff
                    feat[f"Wavelet_L{i}_H_Mean"] = float(np.mean(cH))
                    feat[f"Wavelet_L{i}_H_Std"] = float(np.std(cH))
                    feat[f"Wavelet_L{i}_V_Mean"] = float(np.mean(cV))
                    feat[f"Wavelet_L{i}_V_Std"] = float(np.std(cV))
                    feat[f"Wavelet_L{i}_D_Mean"] = float(np.mean(cD))
                    feat[f"Wavelet_L{i}_D_Std"] = float(np.std(cD))
            except Exception:
                # fill zeros for wavelet if failure
                for i in (1,2):
                    feat.setdefault(f"Wavelet_L{i}_H_Mean", 0.0)
                    feat.setdefault(f"Wavelet_L{i}_H_Std", 0.0)
                    feat.setdefault(f"Wavelet_L{i}_V_Mean", 0.0)
                    feat.setdefault(f"Wavelet_L{i}_V_Std", 0.0)
                    feat.setdefault(f"Wavelet_L{i}_D_Mean", 0.0)
                    feat.setdefault(f"Wavelet_L{i}_D_Std", 0.0)


            results.append(feat)


    return results


# ========== BATCH PROCESS ==========
all_rows = []
mask_files = sorted([f for f in os.listdir(MASK_FOLDER) if f.lower().endswith(('.png','.jpg','.jpeg'))])


for mname in mask_files:
    mask_path = os.path.join(MASK_FOLDER, mname)
    # assume original filename = mask filename with "_mask" removed
    base_name = mname.replace("_mask", "")
    img_path = os.path.join(ORIG_FOLDER, base_name)
    if not os.path.exists(img_path):
        print("[WARN] original missing for", mname)
        continue
    rows = extract_radiomics(img_path, mask_path)
    all_rows.extend(rows)


if len(all_rows) == 0:
    print("[WARN] no features extracted. check folders and filenames.")
else:
    df = pd.DataFrame(all_rows)
    df.to_csv(OUTPUT_CSV, index=False)
    print("Saved features to:", OUTPUT_CSV)