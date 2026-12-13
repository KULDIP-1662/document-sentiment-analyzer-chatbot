"""Build the v2 training and test sets.

    python build_dataset.py --base path/to/selected_data.csv

Inputs
  --base      the original training CSV (text,new_label), ~9.9k rows, used for the v1 model
  data/formal/*.jsonl   formal document-style passages ({"text", "new_label"})

Outputs (in sentiment_model_training/data/)
  train_v2.csv        base rows NOT in the v1 test split + 85% of the formal passages
  test_original.csv   the exact 1,485-row test split the v1 model was scored on (never trained on)
  test_formal.csv     the other 15% of the formal passages (never trained on)

Text is stored cleaned (lower-case, alphanumerics only), as the model sees it.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from preprocessing import clean_text

DATA = Path(__file__).resolve().parents[1] / "data"
LABELS = ["aggressive", "fear", "happy", "neutral", "sad"]


def v1_split(base_csv: Path):
    """Reproduce the split from model_code.ipynb (seeds 1 and 42) that the v1 model was trained with."""
    df = pd.read_csv(base_csv, usecols=["text", "new_label"])
    df.columns = ["text", "label"]
    df.drop_duplicates(inplace=True)
    df.reset_index(drop=True, inplace=True)
    df["text"] = df["text"].apply(clean_text)
    df.drop_duplicates(inplace=True)
    tr, tmp, ytr, ytmp = train_test_split(df["text"].tolist(), df["label"].tolist(), test_size=0.3, random_state=1)
    va, te, yva, yte = train_test_split(tmp, ytmp, test_size=0.5, random_state=42)
    train = pd.DataFrame({"text": tr + va, "label": ytr + yva})
    test = pd.DataFrame({"text": te, "label": yte})
    return train, test


def formal_rows() -> pd.DataFrame:
    rows = []
    for f in sorted((DATA / "formal").glob("*_[0-9].jsonl")):
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError as e:
                    raise SystemExit(f"{f.name}:{n}: bad JSON: {e}")
                rows.append({"text": obj["text"], "label": obj["new_label"].strip().lower(), "source": f.stem})
    df = pd.DataFrame(rows)
    bad = set(df["label"]) - set(LABELS)
    if bad:
        raise SystemExit(f"unknown labels in formal data: {bad}")
    df["text"] = df["text"].apply(clean_text)
    return df.drop_duplicates(subset="text")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, type=Path)
    args = ap.parse_args()

    base_train, test_original = v1_split(args.base)
    formal = formal_rows()
    if formal.empty:
        raise SystemExit("no formal passages found in data/formal/*.jsonl")
    f_train, f_test = train_test_split(formal, test_size=0.15, random_state=7, stratify=formal["label"])

    # No test text may appear in training.
    test_texts = set(test_original["text"]) | set(f_test["text"])
    train = pd.concat([base_train.assign(source="base"), f_train], ignore_index=True)
    train = train[~train["text"].isin(test_texts)].drop_duplicates(subset="text")
    train = train[train["text"].str.len() > 0]

    train[["text", "label", "source"]].to_csv(DATA / "train_v2.csv", index=False)
    test_original.to_csv(DATA / "test_original.csv", index=False)
    f_test[["text", "label"]].to_csv(DATA / "test_formal.csv", index=False)

    print("train_v2:", len(train), train["label"].value_counts().to_dict())
    print("  of which formal:", int((train["source"] != "base").sum()))
    print("test_original:", len(test_original), "test_formal:", len(f_test), f_test["label"].value_counts().to_dict())


if __name__ == "__main__":
    main()
