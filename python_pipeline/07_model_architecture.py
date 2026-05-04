"""
07_model_architecture.py
Maps to original notebook cell IDs: [22]
Defines Encoder-Decoder architecture exactly as in the original notebook.
Encoder: Input(4096) -> Dropout(0.4) -> Dense(256, relu)
Decoder: Input(max_length) -> Embedding(256, mask_zero=True) -> Dropout(0.4) -> LSTM(256)
Merge: add([fe2, se3]) -> Dense(256, relu) -> Dense(vocab_size, softmax)
Also exports model architecture plot.
"""

import os
import argparse
import pickle
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, Dropout, add
from tensorflow.keras.utils import plot_model

from _01_setup_paths import get_paths
from _06_build_tokenizer import load_tokenizer_bundle


def build_model(vocab_size: int, max_length: int) -> Model:
    """
    Build the image captioning model (Encoder-Decoder).
    Architecture matches original notebook exactly.
    """
    # Encoder: image feature layers
    inputs1 = Input(shape=(4096,), name="image_input")
    fe1 = Dropout(0.4)(inputs1)
    fe2 = Dense(256, activation="relu", name="encoder_dense")(fe1)

    # Decoder: sequence feature layers
    inputs2 = Input(shape=(max_length,), name="text_input")
    se1 = Embedding(vocab_size, 256, mask_zero=True, name="embedding")(inputs2)
    se2 = Dropout(0.4)(se1)
    se3 = LSTM(256, name="lstm")(se2)

    # Merge and output
    decoder1 = add([fe2, se3], name="merge")
    decoder2 = Dense(256, activation="relu", name="decoder_dense")(decoder1)
    outputs = Dense(vocab_size, activation="softmax", name="output")(decoder2)

    model = Model(inputs=[inputs1, inputs2], outputs=outputs, name="ImageCaptioner")
    model.compile(loss="categorical_crossentropy", optimizer="adam")
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build and inspect model architecture")
    parser.add_argument("--working", type=str, default=None, help="Override WORKING_DIR")
    parser.add_argument("--plot", action="store_true", help="Save model architecture PNG")
    args = parser.parse_args()

    paths = get_paths(working_dir=args.working)

    # Load tokenizer bundle for vocab_size and max_length
    if not paths["TOKENIZER_PKL"].exists():
        print(f"[ERROR] Tokenizer not found: {paths['TOKENIZER_PKL']}")
        print("[HINT] Run 06_build_tokenizer.py first.")
        exit(1)

    tokenizer, vocab_size, max_length = load_tokenizer_bundle(str(paths["TOKENIZER_PKL"]))
    print(f"[INFO] vocab_size={vocab_size}, max_length={max_length}")

    model = build_model(vocab_size, max_length)
    print("=" * 60)
    print("Model Architecture")
    print("=" * 60)
    model.summary()

    if args.plot:
        plot_path = str(paths["MODEL_PLOT"])
        plot_model(model, to_file=plot_path, show_shapes=True, dpi=96)
        print(f"[SUCCESS] Model plot saved: {plot_path}")
