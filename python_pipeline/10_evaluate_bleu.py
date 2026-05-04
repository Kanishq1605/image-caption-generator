"""
10_evaluate_bleu.py
Maps to original notebook cell IDs: [27]
Computes BLEU-1 and BLEU-2 scores on the test set using corpus_bleu.
"""

import pickle
import argparse
from pathlib import Path

from nltk.translate.bleu_score import corpus_bleu
from tqdm import tqdm

from _01_setup_paths import get_paths
from _04_load_captions import load_captions
from _05_clean_captions import clean_captions
from _06_build_tokenizer import load_tokenizer_bundle
from _11_predict_caption import predict_caption


def evaluate_bleu(model, mapping, features, tokenizer, max_length, test_keys):
    actual, predicted = list(), list()
    for key in tqdm(test_keys, desc="Evaluating"):
        captions = mapping[key]
        y_pred = predict_caption(model, features[key], tokenizer, max_length)
        actual_captions = [caption.split() for caption in captions]
        y_pred = y_pred.split()
        actual.append(actual_captions)
        predicted.append(y_pred)

    bleu1 = corpus_bleu(actual, predicted, weights=(1.0, 0, 0, 0))
    bleu2 = corpus_bleu(actual, predicted, weights=(0.5, 0.5, 0, 0))
    return bleu1, bleu2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate model with BLEU scores")
    parser.add_argument("--base", type=str, default=None)
    parser.add_argument("--working", type=str, default=None)
    args = parser.parse_args()

    paths = get_paths(base_dir=args.base, working_dir=args.working)

    # Load model
    import tensorflow as tf
    model_path = paths["MODEL_KERAS"]
    if not model_path.exists():
        print(f"[ERROR] Model not found: {model_path}")
        exit(1)
    print(f"[INFO] Loading model from {model_path}...")
    model = tf.keras.models.load_model(str(model_path))

    # Load features
    with open(paths["FEATURES_PKL"], "rb") as f:
        features = pickle.load(f)

    # Load captions
    raw = load_captions(str(paths["CAPTIONS_FILE"]))
    mapping = clean_captions(raw)

    # Load tokenizer
    tokenizer, vocab_size, max_length = load_tokenizer_bundle(str(paths["TOKENIZER_PKL"]))

    # Split
    image_ids = list(mapping.keys())
    split = int(len(image_ids) * 0.90)
    test = image_ids[split:]

    bleu1, bleu2 = evaluate_bleu(model, mapping, features, tokenizer, max_length, test)
    print("=" * 60)
    print("BLEU Scores (Test Set)")
    print("=" * 60)
    print(f"  BLEU-1: {bleu1:.6f}")
    print(f"  BLEU-2: {bleu2:.6f}")
    print("=" * 60)
