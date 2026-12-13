"""Train the v2 emotion model: ModernBERT-base with LoRA adapters + an MLP head, mean pooling.

    python build_dataset.py --base path/to/selected_data.csv   # once
    python train_lora.py                                       # GPU recommended (Colab T4: ~1 hour)
    python train_lora.py --limit 200 --epochs 1 --max-length 64  # quick CPU smoke test

Writes head.safetensors, lora.safetensors and config.json to the skill's model/ folder
(or --out), keeping only the epoch with the best validation macro-F1. Score it afterwards
with evaluate.py --model-dir <out>, which uses the skill's own classify.py.

Only small weights are saved: LoRA deltas (~5 MB) + head (<1 MB). The base encoder stays
the public answerdotai/ModernBERT-base.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, ModernBertModel, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "sentiment_model_training" / "data"
DEFAULT_OUT = ROOT / "skill" / "document-emotion-classifier" / "model"
BASE = "answerdotai/ModernBERT-base"
LABELS = ["aggressive", "fear", "happy", "neutral", "sad"]  # alphabetical = LabelEncoder order
TARGETS = ["Wqkv", "Wo", "Wi"]  # ModernBERT attention and MLP projections


class Classifier(nn.Module):
    def __init__(self, encoder, head_hidden: int, n_labels: int):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(nn.Linear(768, head_hidden), nn.GELU(), nn.Dropout(0.2), nn.Linear(head_hidden, n_labels))

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        return self.head((h * m).sum(1) / m.sum(1).clamp(min=1))  # mean pooling


def batches(texts, labels, tok, max_len, bs, shuffle):
    idx = list(range(len(texts)))
    if shuffle:
        random.shuffle(idx)
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        enc = tok([texts[k] for k in j], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        yield enc, torch.tensor([labels[k] for k in j])


@torch.no_grad()
def predict(model, texts, tok, max_len, bs, device, amp):
    model.eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    preds = [0] * len(texts)
    for i in range(0, len(order), bs):
        j = order[i:i + bs]
        enc = tok([texts[k] for k in j], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            out = model(**enc).argmax(-1).tolist()
        for k, p in zip(j, out):
            preds[k] = p
    return preds


def save(model, out: Path, args):
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().float().cpu().contiguous() for k, v in model.head.state_dict().items()},
              str(out / "head.safetensors"))
    lora = {}
    for name, mod in model.encoder.named_modules():
        if hasattr(mod, "lora_A") and "default" in getattr(mod, "lora_A", {}):
            clean = name.replace("base_model.model.", "", 1)
            lora[f"{clean}.lora_A"] = mod.lora_A["default"].weight.detach().float().cpu().contiguous()
            lora[f"{clean}.lora_B"] = mod.lora_B["default"].weight.detach().float().cpu().contiguous()
    save_file(lora, str(out / "lora.safetensors"))
    cfg = {"base_model": BASE, "labels": [l.capitalize() for l in LABELS], "hidden": 768,
           "head_hidden": args.head_hidden, "max_length": args.max_length, "pooling": "mean",
           "lora": {"file": "lora.safetensors", "r": args.r, "alpha": args.alpha}}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, default=DATA / "train_v2.csv")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr-lora", type=float, default=2e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--head-hidden", type=int, default=256)
    ap.add_argument("--formal-weight", type=int, default=2, help="repeat formal rows this many times per epoch")
    ap.add_argument("--limit", type=int, help="use only N training rows (smoke test)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda"
    print("device", device, torch.cuda.get_device_name(0) if amp else "")

    df = pd.read_csv(args.train).dropna()
    if args.limit:
        df = df.groupby("label", group_keys=False).apply(lambda g: g.sample(min(len(g), args.limit // 5), random_state=0))
    tr, va = train_test_split(df, test_size=0.1, random_state=args.seed, stratify=df["label"])
    tr = pd.concat([tr] + [tr[tr["source"] != "base"]] * (args.formal_weight - 1))  # upweight formal text
    lab = {l: i for i, l in enumerate(LABELS)}
    tr_x, tr_y = tr["text"].tolist(), [lab[l] for l in tr["label"]]
    va_x, va_y = va["text"].tolist(), [lab[l] for l in va["label"]]
    print(f"train {len(tr_x)} (formal x{args.formal_weight}), val {len(va_x)}")

    tok = AutoTokenizer.from_pretrained(BASE)
    enc = ModernBertModel.from_pretrained(BASE, reference_compile=False)
    enc = get_peft_model(enc, LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=0.1, target_modules=TARGETS))
    model = Classifier(enc, args.head_hidden, len(LABELS)).to(device)
    enc.print_trainable_parameters()

    opt = torch.optim.AdamW([
        {"params": [p for n, p in model.encoder.named_parameters() if p.requires_grad], "lr": args.lr_lora},
        {"params": model.head.parameters(), "lr": args.lr_head},
    ], weight_decay=0.01)
    steps = args.epochs * ((len(tr_x) + args.batch_size - 1) // args.batch_size)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    scaler = torch.amp.GradScaler(enabled=amp)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    best = -1.0
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); total = 0.0; n = 0
        for enc_b, y in batches(tr_x, tr_y, tok, args.max_length, args.batch_size, shuffle=True):
            enc_b, y = enc_b.to(device), y.to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                loss = loss_fn(model(**enc_b), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            total += loss.item(); n += 1
            if n % 100 == 0:
                print(f"  epoch {ep} step {n} loss {total / n:.4f}", flush=True)
        pv = predict(model, va_x, tok, args.max_length, args.batch_size * 2, device, amp)
        f1 = f1_score(va_y, pv, average="macro"); acc = float(np.mean(np.array(pv) == np.array(va_y)))
        print(f"epoch {ep}: loss {total / max(n, 1):.4f}  val acc {acc:.4f}  val macro-F1 {f1:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if f1 > best:
            best = f1
            save(model, args.out, args)
            print(f"  saved (best so far) to {args.out}")
    print(f"best val macro-F1 {best:.4f}")


if __name__ == "__main__":
    main()
