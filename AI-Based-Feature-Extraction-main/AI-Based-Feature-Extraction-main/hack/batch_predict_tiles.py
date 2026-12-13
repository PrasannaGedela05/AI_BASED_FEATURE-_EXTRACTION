import argparse
import os
import glob

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

from features import extract_features

labels = ["building", "road", "vegetation", "water", "soil", "background"]

model = tf.keras.models.load_model("cnn_model.h5")


def batch_predict(tiles_folder, threshold=0.25, output_csv=None):
    """Run predictions on all tiles and generate a report."""
    
    tile_files = sorted(glob.glob(os.path.join(tiles_folder, "*.png")))
    
    if not tile_files:
        print(f"❌ No PNG tiles found in {tiles_folder}")
        return
    
    print(f"Found {len(tile_files)} tiles. Starting predictions...\n")
    
    results = []
    class_counts = {label: 0 for label in labels}
    
    for idx, tile_path in enumerate(tile_files):
        if (idx + 1) % 50 == 0:
            print(f"[Progress] {idx + 1} / {len(tile_files)}")
        
        # Load and process tile
        image = cv2.imread(tile_path)
        if image is None:
            continue
        
        # Extract features
        features = extract_features(image)
        features = np.array(features).reshape(1, -1)
        features = features / np.max(features)
        
        # Predict (use direct inference to avoid dataset overhead)
        preds = model(features, training=False).numpy()[0]
        
        # Log results
        tile_name = os.path.basename(tile_path)
        detected = []
        
        for i, conf in enumerate(preds):
            if conf > threshold:
                detected.append(labels[i])
                class_counts[labels[i]] += 1
        
        result = {
            "tile": tile_name,
            "detected_classes": ", ".join(detected) if detected else "None",
        }
        
        # Add per-class probabilities
        for i, label in enumerate(labels):
            result[label] = preds[i]
        
        results.append(result)
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    # Print summary
    print("\n" + "=" * 60)
    print("PREDICTION SUMMARY")
    print("=" * 60)
    print(f"Total tiles processed: {len(df)}\n")
    
    print("Class Detection Counts (tiles where class threshold was met):")
    for label in labels:
        count = class_counts[label]
        pct = 100 * count / len(df)
        print(f"  {label:12s}: {count:4d} tiles ({pct:5.1f}%)")
    
    # Average probabilities
    print("\nAverage Class Probabilities:")
    for label in labels:
        avg = df[label].mean()
        print(f"  {label:12s}: {avg:.4f}")
    
    # Distribution of detections per tile
    df["num_detected"] = df["detected_classes"].apply(
        lambda x: 0 if x == "None" else len(x.split(", "))
    )
    print(f"\nTiles with detections: {(df['num_detected'] > 0).sum()} / {len(df)}")
    print(f"Average classes per tile: {df['num_detected'].mean():.2f}")
    
    # Save CSV if requested
    if output_csv:
        df.to_csv(output_csv, index=False)
        print(f"\n✅ Full results saved to: {output_csv}")
    
    return df


def main():
    parser = argparse.ArgumentParser(
        description="Batch predict tiles and generate accuracy report."
    )
    parser.add_argument(
        "--tiles", required=True, help="Path to folder containing tile PNGs"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.25, help="Confidence threshold"
    )
    parser.add_argument(
        "--output", help="Save results to CSV file (optional)"
    )
    args = parser.parse_args()
    
    batch_predict(
        tiles_folder=args.tiles,
        threshold=args.threshold,
        output_csv=args.output,
    )


if __name__ == "__main__":
    main()
