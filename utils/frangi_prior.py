"""Frangi prior extraction module (FEM), Sec. III-B of the paper.

The input DSA image is normalized to [0, 1] and the multiscale Frangi
vesselness is evaluated with sigma in {0.6, 1.0, 1.5, 2.0, 3.0}.  The maximum
response over scales is normalized to an 8-bit prior map.
"""
import argparse
import os

import cv2
import numpy as np
from skimage.filters import frangi
from tqdm import tqdm

# Gaussian scales used in the paper.
SIGMAS = (0.6, 1.0, 1.5, 2.0, 3.0)


def compute_frangi_prior(image, sigmas=SIGMAS):
    """Return the uint8 Frangi prior for a single grayscale DSA image."""
    img_float = image.astype(np.float32) / 255.0
    vesselness = frangi(img_float, sigmas=list(sigmas), black_ridges=True)
    v_min, v_max = float(vesselness.min()), float(vesselness.max())
    if v_max - v_min > 1e-8:
        vesselness = (vesselness - v_min) / (v_max - v_min)
    else:
        vesselness = np.zeros_like(vesselness)
    return (vesselness * 255).astype(np.uint8)


def process_frangi_offline(src_folder, dst_folder, sigmas=SIGMAS):
    """Compute the Frangi prior map of every PNG in src_folder."""
    os.makedirs(dst_folder, exist_ok=True)
    files = [f for f in os.listdir(src_folder) if f.endswith(".png")]
    print("Processing %d images from %s" % (len(files), src_folder))
    for f in tqdm(files, desc="Frangi prior"):
        dst_path = os.path.join(dst_folder, f)
        if os.path.exists(dst_path):
            continue
        img = cv2.imread(os.path.join(src_folder, f), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print("Could not read %s, skipped" % f)
            continue
        cv2.imwrite(dst_path, compute_frangi_prior(img, sigmas))


def main():
    parser = argparse.ArgumentParser(description="Compute Frangi prior maps")
    parser.add_argument("--src", required=True, help="folder with DSA PNG images")
    parser.add_argument("--dst", default=None,
                        help="output folder (default: <src>_frangi1)")
    parser.add_argument("--sigmas", type=float, nargs="+", default=list(SIGMAS))
    args = parser.parse_args()
    dst = args.dst or (args.src.rstrip("/\\") + "_frangi1")
    process_frangi_offline(args.src, dst, tuple(args.sigmas))


if __name__ == "__main__":
    main()
