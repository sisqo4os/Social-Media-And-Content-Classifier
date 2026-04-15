#!/usr/bin/env python3
# =========================================================
# Model  604: Social Media & Content Classifier 4
# Domain : Social Media & Content
# File   : social_media_and_content_classifier_4.onnx
# Output : output_score
# =========================================================
# Classifies outcomes in the Social Media & Content domain using five domain-specific performance indicators (variant 4).
#
# Input features (shape [1, 5]):
#   [0] feature_1                      — Domain-specific feature 1 normalised to 0–1
#   [1] feature_2                      — Domain-specific feature 2 normalised to 0–1
#   [2] feature_3                      — Domain-specific feature 3 normalised to 0–1
#   [3] feature_4                      — Domain-specific feature 4 normalised to 0–1
#   [4] feature_5                      — Domain-specific feature 5 normalised to 0–1
#
# Score < 0.5 → LOW / NEGATIVE ✅
# Score ≥ 0.5 → HIGH / POSITIVE ⚠️
#
# Run : py run_social_media_and_content_classifier_4.py
# Need: pip install onnxruntime numpy
# =========================================================

import numpy as np
import onnxruntime as rt
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "social_media_and_content_classifier_4.onnx")

print(f"\nLoading social_media_and_content_classifier_4.onnx ...")
session = rt.InferenceSession(MODEL_PATH)
print("Model ready!\n")

def predict(values: list) -> dict:
    """Run inference. Pass a list of 5 floats."""
    x = np.array([values], dtype=np.float32)
    score = float(session.run(None, {"features": x})[0][0][0])
    label = "HIGH / POSITIVE ⚠️" if score >= 0.5 else "LOW / NEGATIVE ✅"
    conf  = score if score >= 0.5 else 1 - score
    bar   = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
    return {"score": score, "label": label, "confidence": conf, "bar": bar}

def show(result, values, label=""):
    if label: print(f"  Scenario   : {label}")
    print(f"  Input      : {values}")
    print(f"  Result     : {result['label']}")
    print(f"  Confidence : [{result['bar']}] {result['confidence']*100:.1f}%")
    print(f"  Raw score  : {result['score']:.4f}")
    print()

# ── Demo ──────────────────────────────────────────────────
print("=" * 58)
print(f"  Social Media & Content Classifier 4 — Demo")
print("=" * 58 + "\n")

samples = [
    {"label": "High scenario", "values": [0.9, 0.9, 0.8, 0.9, 0.8], "expected": "HIGH / POSITIVE"},
    {"label": "Low scenario", "values": [0.1, 0.1, 0.2, 0.1, 0.2], "expected": "LOW / NEGATIVE"},
    {"label": "Mid scenario", "values": [0.5, 0.5, 0.5, 0.5, 0.5], "expected": "HIGH / POSITIVE"},
]
for s in samples:
    show(predict(s["values"]), s["values"], s["label"])

# ── Interactive ───────────────────────────────────────────
print("✏️  Type 5 comma-separated values (or 'quit'):")
print(f"   Features: feature_1, feature_2, feature_3, feature_4, feature_5\n")
while True:
    raw = input("   > ").strip()
    if raw.lower() in ("quit","exit","q"): break
    if not raw: continue
    try:
        vals = [float(x) for x in raw.split(",")]
        if len(vals) != 5: print(f"   Need exactly 5 values\n"); continue
        show(predict(vals), vals)
    except ValueError:
        print("   Numbers only, please\n")
