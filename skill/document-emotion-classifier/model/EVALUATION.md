# Evaluation

Model v2: ModernBERT-base fine-tuned with LoRA adapters, mean pooling, trained on the original
emotion dataset plus 1,275 formal document-style passages. None of the test sets below were used
in training.

| Test set | Texts | v1 (frozen encoder) | **v2 (this model)** |
|---|---|---|---|
| Original held-out split (mostly social-media posts, human-written) | 1,485 | 80.7% | **86.4%** |
| Formal document-style passages (letters, reports, reviews, notices) | 225 | 41.3% | **97.8%** |
| Hand-written document passages, 5 per label | 25 | 15 / 25 | **25 / 25** |

## Per label, v2

| | Original split (correct) | Formal passages (correct) |
|---|---|---|
| Aggressive | 225 / 281 | 44 / 45 |
| Fear | 279 / 321 | 43 / 45 |
| Happy | 266 / 293 | 44 / 45 |
| Neutral | 265 / 301 | 45 / 45 |
| Sad | 248 / 289 | 44 / 45 |

Macro F1: 0.864 on the original split, 0.978 on the formal passages.

## How to read these numbers

- The original split is real human-written text and is the most reliable measure: **86.4%**.
- The formal passages and the 25 hand-written passages were written with an AI model in a document
  register. They show that v1's main weakness (formal text, especially fear, which v1 called sad)
  is fixed, but real-world documents are messier and mix emotions, so expect accuracy on them to be
  closer to the original-split figure than to 97.8%.
- Known failures from spot checks: sarcastic praise is read as Happy, and very short neutral
  messages ("Please call me when you get this.") can get a confident non-neutral label.
- Long documents are scored in 512-token chunks whose probabilities are averaged by length. A
  document that mixes emotions will show it in `scores` and in `--per-chunk` output rather than in
  the single `label`.
