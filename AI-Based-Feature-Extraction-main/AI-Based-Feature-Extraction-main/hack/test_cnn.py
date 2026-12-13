import os
import argparse
import glob
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
labels = ["building", "road", "vegetation", "water", "soil", "background"]

# Updated Path for fine-tuned model
MODEL_PATH = "mobilenet_model_finetuned.h5"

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
    non_veg = cv2.bitwise_not(veg_mask)
    non_water = cv2.bitwise_not(water_mask)
    non_soil = cv2.bitwise_not(soil_mask)
    
    clean_mask = cv2.bitwise_and(non_veg, non_water)
    clean_mask = cv2.bitwise_and(clean_mask, non_soil)
    building_mask = cv2.bitwise_and(edges, clean_mask)

    veg_r = np.sum(veg_mask > 0) / total
    water_r = np.sum(water_mask > 0) / total
    soil_r = np.sum(soil_mask > 0) / total
    road_r = np.sum(road_mask > 0) / total
    building_r = np.sum(building_mask > 0) / total

    tile_labels = {
        "building": int(building_r > threshold),
        "road": int(road_r > threshold),
        "vegetation": int(veg_r > threshold),
        "water": int(water_r > threshold),
        "soil": int(soil_r > threshold),
        "background": int(
            veg_r < threshold
            and water_r < threshold
            and soil_r < threshold
            and road_r < threshold
            and building_r < threshold
        ),
    }
    return tile_labels


def test_model_accuracy(tiles_folder, threshold=0.25, output_csv=None):
    tile_files = sorted(glob.glob(os.path.join(tiles_folder, "*.png")))
    if not tile_files:
        print(f"❌ No PNG tiles found in {tiles_folder}")
        return

    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model not found at {MODEL_PATH}. Did you run train_cnn.py first?")
        return
        
    print(f"Loading Fine-Tuned True CNN Model from {MODEL_PATH}...")
    model = tf.keras.models.load_model(MODEL_PATH)
    
    print(f"Found {len(tile_files)} test tiles. Predicting...")
    results = []
    y_true_all = {label: [] for label in labels}
    y_pred_all = {label: [] for label in labels}

    for idx, tile_path in enumerate(tile_files):
        if (idx + 1) % 100 == 0:
            print(f"[{idx + 1}/{len(tile_files)}]")

        original_image = cv2.imread(tile_path)
        if original_image is None: continue
        gt_labels = generate_tile_labels(original_image)

        image_resized = cv2.resize(original_image, (256, 256))
        image_rgb = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB)
        image_rgb = image_rgb.astype("float32")
        image_ready = tf.keras.applications.mobilenet_v2.preprocess_input(image_rgb)
        image_ready = np.expand_dims(image_ready, axis=0)

        preds = model.predict(image_ready, verbose=0)[0]
        tile_name = os.path.basename(tile_path)
        result = {"tile": tile_name}

        for i, label in enumerate(labels):
            pred_label = 1 if preds[i] > threshold else 0
            gt_label = gt_labels[label]

            result[f"gt_{label}"] = gt_label
            result[f"pred_{label}"] = pred_label
            result[f"conf_{label}"] = preds[i]

            y_true_all[label].append(gt_label)
            y_pred_all[label].append(pred_label)

        results.append(result)

    df = pd.DataFrame(results)
    metrics = {}
    for label in labels:
        y_true = y_true_all[label]
        y_pred = y_pred_all[label]
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        metrics[label] = {
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }

    print("\n" + "=" * 80)
    print("🚀 FINE-TUNED CNN MODEL ACCURACY TEST REPORT (MobileNetV2)")
    print("=" * 80)
    print(f"Total tiles tested: {len(df)}")
    print(f"Prediction threshold: {threshold}\n")

    print("-" * 80)
    print(f"{'Class':<15} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
    print("-" * 80)

    for label in labels:
        m = metrics[label]
        print(f"{label:<15} {m['accuracy']:.4f}      {m['precision']:.4f}       {m['recall']:.4f}       {m['f1']:.4f}")

    overall_acc = np.mean([metrics[label]["accuracy"] for label in labels])
    print("-" * 80)
    print(f"{'OVERALL':<15} {overall_acc:.4f}   <-- TARGET >= 0.9000")
    print("=" * 80 + "\n")

    if output_csv:
        df.to_csv(output_csv, index=False)
        print(f"✅ Detailed results saved to: {output_csv}\n")

    return df, metrics

def main():
    parser = argparse.ArgumentParser(description="Test Fine-Tuned CNN Model on tiles.")
    parser.add_argument("--tiles", required=True, help="Path to folder containing tile PNGs")
    parser.add_argument("--threshold", type=float, default=0.25, help="Prediction confidence threshold (default: 0.25)")
    parser.add_argument("--output", help="Save detailed results to CSV")
    args = parser.parse_args()
    test_model_accuracy(tiles_folder=args.tiles, threshold=args.threshold, output_csv=args.output)

if __name__ == "__main__":
    main()
