import argparse
import os

import cv2
import numpy as np


def resolve_input_path(input_path):
    if os.path.exists(input_path):
        return input_path

    # Convenience fallback: look inside dataset folder when only filename is passed.
    dataset_candidate = os.path.join("dataset", input_path)
    if os.path.exists(dataset_candidate):
        return dataset_candidate

    return input_path


def is_background_tile(
    tile,
    std_threshold=6.0,
    black_or_white_ratio_threshold=0.98,
    combined_extreme_ratio_threshold=0.90,
):
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    std = float(np.std(gray))
    if std <= std_threshold:
        return True

    # Treat tiles dominated by near-black or near-white pixels as background.
    black_ratio = float(np.mean(gray <= 8))
    white_ratio = float(np.mean(gray >= 247))
    combined_extreme_ratio = float(np.mean((gray <= 8) | (gray >= 247)))

    if (
        black_ratio >= black_or_white_ratio_threshold
        or white_ratio >= black_or_white_ratio_threshold
        or combined_extreme_ratio >= combined_extreme_ratio_threshold
    ):
        return True

    return False


def tile_image(
    input_path,
    output_dir,
    tile_size=256,
    prefix="tile",
    pad_edges=True,
    skip_background=True,
    clean_output=False,
):
    input_path = resolve_input_path(input_path)
    image = cv2.imread(input_path)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {input_path}")

    h, w = image.shape[:2]
    os.makedirs(output_dir, exist_ok=True)

    if clean_output:
        for name in os.listdir(output_dir):
            if name.lower().endswith(".png"):
                os.remove(os.path.join(output_dir, name))

    written = 0
    skipped_partial = 0
    skipped_background = 0
    tile_index = 0

    for y in range(0, h, tile_size):
        for x in range(0, w, tile_size):
            tile = image[y : y + tile_size, x : x + tile_size]

            if tile.shape[0] < tile_size or tile.shape[1] < tile_size:
                if not pad_edges:
                    skipped_partial += 1
                    continue

                padded = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
                padded[: tile.shape[0], : tile.shape[1]] = tile
                tile = padded

            if skip_background and is_background_tile(tile):
                skipped_background += 1
                continue

            tile_name = f"{prefix}_{tile_index}.png"
            tile_path = os.path.join(output_dir, tile_name)
            cv2.imwrite(tile_path, tile)
            written += 1
            tile_index += 1

    print(f"Input image: {input_path}")
    print(f"Image size: {w}x{h}")
    print(f"Tile size: {tile_size}x{tile_size}")
    print(f"Output folder: {output_dir}")
    print(f"Tiles written: {written}")
    print(f"Partial tiles skipped: {skipped_partial}")
    print(f"Background tiles skipped: {skipped_background}")


def main():
    parser = argparse.ArgumentParser(description="Split an image into PNG tiles.")
    parser.add_argument("--input", required=True, help="Path to input image")
    parser.add_argument("--output", required=True, help="Output folder for tiles")
    parser.add_argument("--tile-size", type=int, default=256, help="Tile width/height")
    parser.add_argument("--prefix", default="tile", help="Tile filename prefix")
    parser.add_argument(
        "--no-pad-edges",
        action="store_true",
        help="Skip partial edge tiles instead of padding to tile size",
    )
    parser.add_argument(
        "--keep-background",
        action="store_true",
        help="Keep near-empty black/white tiles instead of skipping them",
    )
    parser.add_argument(
        "--clean-output",
        action="store_true",
        help="Delete existing PNG files in output folder before writing new tiles",
    )
    args = parser.parse_args()

    tile_image(
        input_path=args.input,
        output_dir=args.output,
        tile_size=args.tile_size,
        prefix=args.prefix,
        pad_edges=not args.no_pad_edges,
        skip_background=not args.keep_background,
        clean_output=args.clean_output,
    )


if __name__ == "__main__":
    main()
