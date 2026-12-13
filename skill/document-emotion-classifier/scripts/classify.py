"""Classify the dominant emotion of a document (PDF, TXT or MD) or of raw text.

Labels: Aggressive, Fear, Happy, Neutral, Sad.
Model:  answerdotai/ModernBERT-base (downloaded from Hugging Face) + the small trained files in model/:
        head.safetensors, optional lora.safetensors (merged into the encoder at load), config.json.

Usage:
    python classify.py report.pdf notes.txt
    python classify.py --text "I can't believe how great this turned out"
    python classify.py report.pdf --per-chunk

Prints one JSON object per input to stdout.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file
from transformers import AutoTokenizer, ModernBertModel

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"


def clean_text(text: str) -> str:
    """Same normalisation the model was trained with."""
    text = re.sub(r"\s+", " ", text).strip().lower()
    return re.sub(r"[^a-z0-9\s]", "", text)


def extract_text(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="ignore")


class EmotionClassifier:
    def __init__(self, model_dir: Path = MODEL_DIR, device: str | None = None):
        cfg = json.loads((model_dir / "config.json").read_text())
        self.labels = cfg["labels"]
        self.max_length = cfg["max_length"]
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.pooling = cfg.get("pooling", "cls")
        self.tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
        self.encoder = ModernBertModel.from_pretrained(cfg["base_model"], reference_compile=False)
        if "lora" in cfg:
            self._apply_lora(model_dir / cfg["lora"]["file"], cfg["lora"]["alpha"] / cfg["lora"]["r"])
        self.encoder.to(self.device).eval()
        self.head = nn.Sequential(
            nn.Linear(cfg["hidden"], cfg["head_hidden"]),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(cfg["head_hidden"], len(self.labels)),
        )
        self.head.load_state_dict(load_file(str(model_dir / "head.safetensors")))
        self.head.to(self.device).eval()

    @torch.no_grad()
    def _apply_lora(self, path: Path, scale: float) -> None:
        """Merge LoRA deltas into the encoder: W += scale * B @ A. Avoids needing peft at inference."""
        tensors = load_file(str(path))
        modules = {k.rsplit(".", 1)[0] for k in tensors}
        for name in modules:
            weight = self.encoder.get_submodule(name).weight
            weight += scale * (tensors[f"{name}.lora_B"] @ tensors[f"{name}.lora_A"]).to(weight.dtype)

    def _pool(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.pooling == "mean":
            m = mask.unsqueeze(-1).to(hidden.dtype)
            return (hidden * m).sum(1) / m.sum(1).clamp(min=1)
        return hidden[:, 0, :]

    def _chunks(self, text: str) -> list[list[int]]:
        """Split a long text into windows that fit the length the model was trained on."""
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        size = self.max_length - 2  # room for [CLS] and [SEP]
        return [ids[i:i + size] for i in range(0, max(len(ids), 1), size)]

    @torch.no_grad()
    def _probs(self, chunks: list[list[int]], batch_size: int = 8) -> torch.Tensor:
        out = []
        for i in range(0, len(chunks), batch_size):
            # Add [CLS]/[SEP] explicitly: build_inputs_with_special_tokens is a no-op on this fast
            # tokenizer, and the head reads the [CLS] position, so without it predictions are garbage.
            cls, sep = self.tokenizer.cls_token_id, self.tokenizer.sep_token_id
            batch = [[cls, *c, sep] for c in chunks[i:i + batch_size]]
            enc = self.tokenizer.pad({"input_ids": batch}, return_tensors="pt").to(self.device)
            pooled = self._pool(self.encoder(**enc).last_hidden_state, enc["attention_mask"])
            out.append(torch.softmax(self.head(pooled), dim=-1).cpu())
        return torch.cat(out)

    def predict_batch(self, texts: list[str], batch_size: int = 8) -> list[str]:
        """One label per short text (no chunking). Used for evaluation."""
        ids = [self.tokenizer.encode(clean_text(t), add_special_tokens=False)[: self.max_length - 2] for t in texts]
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))  # less padding per batch
        probs = self._probs([ids[i] for i in order], batch_size)
        labels = [None] * len(texts)
        for p, i in zip(probs, order):
            labels[i] = self.labels[int(p.argmax())]
        return labels

    def classify(self, text: str, per_chunk: bool = False) -> dict:
        cleaned = clean_text(text)
        if not cleaned:
            return {"error": "no extractable text (scanned PDF? try OCR first)"}
        chunks = self._chunks(cleaned)
        probs = self._probs(chunks)
        weights = torch.tensor([len(c) for c in chunks], dtype=torch.float)
        doc = (probs * weights[:, None]).sum(0) / weights.sum()  # token-weighted average
        result = {
            "label": self.labels[int(doc.argmax())],
            "scores": {l: round(float(p) * 100, 2) for l, p in zip(self.labels, doc)},
            "chunks": len(chunks),
            "tokens": int(weights.sum()),
        }
        if per_chunk:
            result["per_chunk"] = [
                {"chunk": i, "label": self.labels[int(p.argmax())], "confidence": round(float(p.max()) * 100, 2)}
                for i, p in enumerate(probs)
            ]
        return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path, help="PDF, TXT or MD files")
    ap.add_argument("--text", help="classify this text instead of files")
    ap.add_argument("--per-chunk", action="store_true", help="also report the label of each chunk")
    ap.add_argument("--device", help="cpu or cuda (default: cuda if available)")
    args = ap.parse_args()
    if not args.files and args.text is None:
        ap.error("give at least one file or --text")

    clf = EmotionClassifier(device=args.device)
    status = 0
    inputs = [("--text", args.text)] if args.text is not None else []
    for f in args.files:
        if not f.is_file():
            print(json.dumps({"input": str(f), "error": "file not found"}))
            status = 1
            continue
        try:
            inputs.append((str(f), extract_text(f)))
        except Exception as e:  # unreadable or encrypted PDF etc.
            print(json.dumps({"input": str(f), "error": f"could not read: {e}"}))
            status = 1
    for name, text in inputs:
        print(json.dumps({"input": name, **clf.classify(text, per_chunk=args.per_chunk)}, ensure_ascii=False))
    return status


if __name__ == "__main__":
    sys.exit(main())
