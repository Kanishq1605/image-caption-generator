"""
09_train_model.py
Maps to original notebook cell IDs: [20, 23, 24]
Training loop with data generator, gc.collect(), tf.keras.backend.clear_session()
every 5 epochs, saves best_model.keras after each epoch.
"""

import os
import gc
import pickle
import argparse
from pathlib import Path

import tensorflow as tf
from _01_setup_paths import get_paths
from _04_load_captions import load_captions
from _05_clean_captions import clean_captions
from _06_build_tokenizer import load_tokenizer_bundle
from _07_model_architecture import build_model
from _08_data_generator import data_generator


def train(
    epochs: int = 30,
    batch_size: int = 64,
    working_dir: str = None,
    base_dir: str = None,
):
    paths = get_paths(base_dir=base_dir, working_dir=working_dir)

    # Load artifacts
    print("[INFO] Loading features...")
    with open(paths["FEATURES_PKL"], "rb") as f:
        features = pickle.load(f)

    print("[INFO] Loading captions...")
    raw = load_captions(str(paths["CAPTIONS_FILE"]))
    mapping = clean_captions(raw)

    print("[INFO] Loading tokenizer...")
    tokenizer, vocab_size, max_length = load_tokenizer_bundle(str(paths["TOKENIZER_PKL"]))

    # Train/test split (90/10)
    image_ids = list(mapping.keys())
    split = int(len(image_ids) * 0.90)
    train_keys = image_ids[:split]
    test_keys = image_ids[split:]

    print(f"[INFO] Train: {len(train_keys)} images, Test: {len(test_keys)} images")

    # Build model
    model = build_model(vocab_size, max_length)
    model.summary()

    steps = len(train_keys) // batch_size
    print(f"[INFO] steps_per_epoch = {steps}")

    # Training loop
    for i in range(epochs):
        print(f"\nEpoch {i+1}/{epochs}")
        generator = data_generator(
            train_keys, mapping, features, tokenizer,
            max_length, vocab_size, batch_size
        )
        model.fit(generator, epochs=1, steps_per_epoch=steps, verbose=1)

        # Save in native Keras format (no HDF5 warning)
        model.save(str(paths["MODEL_KERAS"]))

        del generator
        gc.collect()

        if (i + 1) % 5 == 0:
            tf.keras.backend.clear_session()
            model = tf.keras.models.load_model(str(paths["MODEL_KERAS"]))
            print(f"  Session cleared and model reloaded at epoch {i+1}")

    # Final save (legacy H5 also requested for compatibility)
    h5_path = str(paths["WORKING_DIR"] / "best_model.h5")
    model.save(h5_path)
    print(f"[SUCCESS] Training complete. Model saved to:")
    print(f"  Keras: {paths['MODEL_KERAS']}")
    print(f"  H5:    {h5_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train image captioning model")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--base", type=str, default=None)
    parser.add_argument("--working", type=str, default=None)
    args = parser.parse_args()

    train(epochs=args.epochs, batch_size=args.batch_size, base_dir=args.base, working_dir=args.working)
