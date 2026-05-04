"""
12_demo_inference.py
Maps to original notebook cell IDs: [30, 31]
Loads a trained model, tokenizer, and features; runs prediction on a single image;
displays actual vs predicted captions with matplotlib rendering.
"""

import os
import pickle
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

import tensorflow as tf
from _01_setup_paths import get_paths
from _04_load_captions import load_captions
from _05_clean_captions import clean_captions
from _06_build_tokenizer import load_tokenizer_bundle
from _11_predict_caption import predict_caption
from _03_extract_features import build_vgg16_feature_extractor, extract_image_features


def generate_caption_for_image(
    image_name: str,
    model,
    mapping,
    features,
    tokenizer,
    max_length,
    base_dir: str,
    show_plot: bool = True,
):
    """
    Run inference on a single image and optionally display results.
    """
    image_id = image_name.split(".")[0]
    img_path = Path(base_dir) / "Images" / image_name

    if not img_path.exists():
        print(f"[ERROR] Image not found: {img_path}")
        return None

    image = Image.open(img_path)

    print("-" * 50)
    print("ACTUAL CAPTIONS")
    print("-" * 50)
    actual_captions = mapping.get(image_id, [])
    for caption in actual_captions:
        print(caption)

    # Use precomputed feature if available, else extract on-the-fly
    if image_id in features:
        image_feature = features[image_id]
    else:
        print("[WARN] Feature not found, extracting on-the-fly...")
        vgg = build_vgg16_feature_extractor()
        image_feature = extract_image_features(str(img_path), vgg)

    y_pred = predict_caption(model, image_feature, tokenizer, max_length)
    print("-" * 50)
    print("PREDICTED CAPTION")
    print("-" * 50)
    print(y_pred)

    if show_plot:
        plt.figure(figsize=(8, 8))
        plt.imshow(image)
        plt.axis("off")
        plt.title(f"Predicted: {y_pred}", wrap=True)
        plt.tight_layout()
        plt.show()

    return y_pred


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Demo inference on a single image")
    parser.add_argument("--image", type=str, required=True, help="Image filename (e.g., 1001773457_577c3a7d70.jpg)")
    parser.add_argument("--base", type=str, default=None, help="Override BASE_DIR")
    parser.add_argument("--working", type=str, default=None, help="Override WORKING_DIR")
    parser.add_argument("--no-plot", action="store_true", help="Print only, do not show matplotlib")
    args = parser.parse_args()

    paths = get_paths(base_dir=args.base, working_dir=args.working)

    # Load model
    model = tf.keras.models.load_model(str(paths["MODEL_KERAS"]))

    # Load features
    with open(paths["FEATURES_PKL"], "rb") as f:
        features = pickle.load(f)

    # Load captions mapping
    raw = load_captions(str(paths["CAPTIONS_FILE"]))
    mapping = clean_captions(raw)

    # Load tokenizer
    tokenizer, vocab_size, max_length = load_tokenizer_bundle(str(paths["TOKENIZER_PKL"]))

    generate_caption_for_image(
        image_name=args.image,
        model=model,
        mapping=mapping,
        features=features,
        tokenizer=tokenizer,
        max_length=max_length,
        base_dir=str(paths["BASE_DIR"]),
        show_plot=not args.no_plot,
    )
