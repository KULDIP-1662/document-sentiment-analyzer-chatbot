"""Score a model folder with the skill's own classify.py on the fixed test sets.

    python evaluate_skill.py                          # the shipped model
    python evaluate_skill.py --model-dir path/to/model --sets probe formal

Test sets (sentiment_model_training/data/), none of which any model is trained on:
  original  test_original.csv  1,485 rows, the v1 held-out split (mostly social-media text)
  formal    test_formal.csv    held-out 15% of the formal document-style passages
  probe     test_probe.csv     25 hand-written document passages, 5 per label
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "skill" / "document-emotion-classifier" / "scripts"))
from classify import EmotionClassifier  # noqa: E402

DATA = ROOT / "sentiment_model_training" / "data"
SETS = {"original": "test_original.csv", "formal": "test_formal.csv", "probe": "test_probe.csv"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=ROOT / "skill" / "document-emotion-classifier" / "model")
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    ap.add_argument("--json", type=Path, help="also write the summary here")
    args = ap.parse_args()

    clf = EmotionClassifier(model_dir=args.model_dir)
    names = clf.labels
    summary = {}
    for s in args.sets:
        path = DATA / SETS[s]
        if not path.exists():
            print(f"skip {s}: {path.name} not found")
            continue
        df = pd.read_csv(path)
        y = [l.capitalize() for l in df["label"]]
        t = time.time()
        pred = clf.predict_batch(df["text"].tolist(), batch_size=16)
        acc = sum(p == g for p, g in zip(pred, y)) / len(y)
        f1 = f1_score(y, pred, average="macro", labels=names)
        per = {n: f"{sum(p == g == n for p, g in zip(pred, y))}/{y.count(n)}" for n in names}
        summary[s] = {"n": len(y), "accuracy": round(acc, 4), "macro_f1": round(f1, 4), "per_label_correct": per}
        print(f"\n=== {s}: n={len(y)}  accuracy {acc:.4f}  macro-F1 {f1:.4f}  ({time.time() - t:.0f}s)")
        print("correct per label:", per)
        print(classification_report(y, pred, labels=names, digits=3, zero_division=0))
        print("confusion (rows = true, cols = predicted):", names)
        print(confusion_matrix(y, pred, labels=names))
    if args.json:
        args.json.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
