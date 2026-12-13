import os
import argparse
import glob
import cv2
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from skimage.feature import graycomatrix, graycoprops
from scipy import stats
from scipy.fftpack import fft2

labels = ["building", "road", "vegetation", "water", "soil", "background"]
MODEL_PATH = "rf_model.pkl"
SCALER_PATH = "rf_scaler.pkl"

def extract_features(image):
    image = cv2.resize(image, (256, 256))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mean, std, min_val, max_val = np.mean(gray), np.std(gray), np.min(gray), np.max(gray)
    glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    contrast, energy = graycoprops(glcm, 'contrast')[0, 0], graycoprops(glcm, 'energy')[0, 0]
    homogeneity, correlation = graycoprops(glcm, 'homogeneity')[0, 0], graycoprops(glcm, 'correlation')[0, 0]

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(float)
    h_mean, s_mean, v_mean = np.mean(hsv[:, :, 0]), np.mean(hsv[:, :, 1]), np.mean(hsv[:, :, 2])
    s_std, h_std = np.std(hsv[:, :, 1]), np.std(hsv[:, :, 0])

    hist_features = []
    for channel_idx in range(3):
        channel = image[:, :, channel_idx].astype(np.float32)
        hist = cv2.calcHist([channel], [0], None, [256], [0, 256]).ravel()
        hist_normalized = hist / (hist.sum() + 1e-10)
        entropy = -np.sum(hist_normalized * np.log2(hist_normalized + 1e-10))
        skewness = stats.skew(channel.ravel())
        hist_features.extend([entropy, skewness])

    fft_spectrum = np.abs(fft2(gray))
    fft_spectrum_shifted = np.fft.fftshift(fft_spectrum)
    fft_energy = np.sum(fft_spectrum ** 2)
    fft_normalized = fft_spectrum.ravel() / (fft_spectrum.sum() + 1e-10)
    fft_entropy = -np.sum(fft_normalized * np.log2(fft_normalized + 1e-10))
    
    rows, cols = np.meshgrid(np.arange(fft_spectrum.shape[0]), np.arange(fft_spectrum.shape[1]), indexing='ij')
    centroid_row = np.sum(rows * fft_spectrum) / (np.sum(fft_spectrum) + 1e-10)
    centroid_col = np.sum(cols * fft_spectrum) / (np.sum(fft_spectrum) + 1e-10)
    spectral_centroid = np.sqrt(centroid_row**2 + centroid_col**2)
    
    h, w = fft_spectrum.shape
    low_freq_mask = np.zeros_like(fft_spectrum)
    low_freq_mask[h//4:3*h//4, w//4:3*w//4] = 1
    fft_energy_concentration = np.sum(fft_spectrum * low_freq_mask) / (np.sum(fft_spectrum) + 1e-10)

    return [
        mean, std, min_val, max_val, contrast, energy, homogeneity, correlation,
        h_mean, s_mean, v_mean, s_std, h_std, v_mean - mean,
        hist_features[0], hist_features[1], hist_features[2], hist_features[3], hist_features[4], hist_features[5],
        fft_energy, fft_entropy, spectral_centroid, fft_energy_concentration
    ]

def generate_tile_labels(tile_image, threshold=0.08):
    h, w = tile_image.shape[:2]
    total = h * w
    hsv = cv2.cvtColor(tile_image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(tile_image, cv2.COLOR_BGR2GRAY)
    
    veg_mask = cv2.inRange(hsv, (35, 40, 40), (85, 255, 255))
    water_mask = cv2.inRange(hsv, (90, 50, 50), (130, 255, 255))
    soil_mask = cv2.inRange(hsv, (10, 50, 50), (25, 255, 255))
    road_mask = cv2.inRange(hsv, (0, 0, 60), (180, 50, 200))

    edges = cv2.Canny(gray, 80, 150)
    clean_mask = cv2.bitwise_and(cv2.bitwise_not(veg_mask), cv2.bitwise_not(water_mask))
    clean_mask = cv2.bitwise_and(clean_mask, cv2.bitwise_not(soil_mask))
    building_mask = cv2.bitwise_and(edges, clean_mask)

    ratios = {
        "building": np.sum(building_mask > 0) / total,
        "road": np.sum(road_mask > 0) / total,
        "vegetation": np.sum(veg_mask > 0) / total,
        "water": np.sum(water_mask > 0) / total,
        "soil": np.sum(soil_mask > 0) / total
    }

    tile_labels = {k: int(v > threshold) for k, v in ratios.items()}
    tile_labels["background"] = int(all(v < threshold for v in ratios.values()))
    return tile_labels

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiles", required=True)
    args = parser.parse_args()

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    
    tile_files = sorted(glob.glob(os.path.join(args.tiles, "*.png")))
    print(f"Loaded Random Forest model. Testing on {len(tile_files)} tiles...")
    
    y_true_all = {l: [] for l in labels}
    y_pred_all = {l: [] for l in labels}

    for idx, path in enumerate(tile_files):
        if (idx+1)%100==0: print(f"[{idx+1}/{len(tile_files)}]")
        image = cv2.imread(path)
        if image is None: continue
        
        gt = generate_tile_labels(image)
        feats = extract_features(image)
        feats_scaled = scaler.transform([feats])
        
        preds = model.predict(feats_scaled)[0]
        
        for i, l in enumerate(labels):
            y_true_all[l].append(gt[l])
            y_pred_all[l].append(preds[i])

    metrics = {}
    print("\n" + "="*80)
    print("🌲 RANDOM FOREST ACCURACY TEST REPORT")
    print("="*80)
    print(f"{'Class':<15} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-" * 80)
    
    for l in labels:
        acc = accuracy_score(y_true_all[l], y_pred_all[l])
        prec = precision_score(y_true_all[l], y_pred_all[l], zero_division=0)
        rec = recall_score(y_true_all[l], y_pred_all[l], zero_division=0)
        f1 = f1_score(y_true_all[l], y_pred_all[l], zero_division=0)
        metrics[l] = acc
        print(f"{l:<15} {acc:.4f}      {prec:.4f}       {rec:.4f}       {f1:.4f}")

    overall_acc = np.mean(list(metrics.values()))
    print("-" * 80)
    print(f"OVERALL         {overall_acc:.4f}   <-- TARGET >= 0.9000")
    print("=" * 80)

if __name__ == "__main__":
    main()
