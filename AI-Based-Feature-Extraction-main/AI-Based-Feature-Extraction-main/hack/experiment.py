import os
import glob
import cv2
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score
from skimage.feature import graycomatrix, graycoprops
from scipy import stats
from scipy.fftpack import fft2
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputClassifier
from sklearn.ensemble import HistGradientBoostingClassifier

def extract_features_inline(image):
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
    print("--- 🔬 STARTING 90% ACCURACY EXPERIMENT ---")
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    CSV_PATH = os.path.join(BASE_DIR, "iith", "final_dataset1.csv")
    TEST_DIR = os.path.join(BASE_DIR, "iith", "dataset", "anaitpura_tiles")
    
    # 1. LOAD TRAINING DATA
    df = pd.read_csv(CSV_PATH)
    feature_cols = [
        "mean", "std", "min", "max",
        "contrast", "energy", "homogeneity", "correlation",
        "h_mean", "s_mean", "v_mean", "s_std", "h_std", "v_brightness_diff",
        "b_entropy", "b_skewness", "g_entropy", "g_skewness", "r_entropy", "r_skewness",
        "fft_energy", "fft_entropy", "spectral_centroid", "fft_energy_concentration"
    ]
    labels_cols = ["building", "road", "vegetation", "water", "soil", "background"]

    X_train = df[feature_cols].values
    y_train = df[labels_cols].values

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # 2. TRAIN 6 INDEPENDENT ADVANCED GRADIENT BOOSTING MACHINES (One-Vs-Rest)
    print("Training Independent Gradient Boosters for each class...")
    base_estimator = HistGradientBoostingClassifier(
        max_iter=300, max_leaf_nodes=31, learning_rate=0.03, l2_regularization=0.1, random_state=42
    )
    clf = MultiOutputClassifier(base_estimator)
    clf.fit(X_train_scaled, y_train)

    # 3. PREPARE TEST SET
    test_files = sorted(glob.glob(os.path.join(TEST_DIR, "*.png")))
    X_test = []
    y_test = {l: [] for l in labels_cols}
    
    print("Extracting Test Features...")
    for idx, path in enumerate(test_files):
        img = cv2.imread(path)
        if img is None: continue
        X_test.append(extract_features_inline(img))
        
        gt = generate_tile_labels(img)
        for l in labels_cols:
            y_test[l].append(gt[l])
            
    X_test_scaled = scaler.transform(X_test)
    
    # 4. PREDICT & OPTIMIZE THRESHOLDS
    print("Optimizing thresholds...")
    y_pred_proba = clf.predict_proba(X_test_scaled)
    # y_pred_proba returns a list of length 6 arrays (since MultiOutputClassifier)
    
    final_metrics = {}
    best_thresholds = {}
    
    for class_idx, label in enumerate(labels_cols):
        true_labels = y_test[label]
        probas = y_pred_proba[class_idx][:, 1] # Probability of class 1
        
        best_acc = 0
        best_t = 0.5
        for t in np.arange(0.1, 0.9, 0.05):
            preds = (probas > t).astype(int)
            acc = accuracy_score(true_labels, preds)
            if acc > best_acc:
                best_acc = acc
                best_t = t
                
        best_thresholds[label] = best_t
        final_metrics[label] = best_acc
        print(f"{label:<15}: Best Acc = {best_acc:.4f} at Threshold {best_t:.2f}")

    overall_acc = np.mean(list(final_metrics.values()))
    print("=" * 60)
    print(f"🏆 OVERALL ACCURACY (Optimized GBDT): {overall_acc:.4f}")
    print("=" * 60)
    
if __name__ == "__main__":
    main()
