---
name: document-emotion-classifier
description: Classify the dominant emotion of a PDF, text file or passage as Aggressive, Fear, Happy, Neutral or Sad, with a percentage score for each, using a fine-tuned ModernBERT model that runs locally. Use when the user asks about the emotion, tone or mood of a document, wants to triage complaints, feedback, reviews, messages or support tickets by emotion, or wants to find which parts of a long document are aggressive, fearful or sad.
---

# Document emotion classifier

Runs a local classifier and returns one of five emotion labels for a document, plus a score for every label.

| Label | Typical text |
|---|---|
| Aggressive | insults, threats, hostile or abusive wording |
| Fear | worry, anxiety, feeling threatened or unsafe |
| Happy | joy, gratitude, excitement, satisfaction |
| Neutral | factual or informational text with no clear emotion |
| Sad | loss, disappointment, grief, loneliness |

## Requirements

- Python 3.10 or newer.
- Install once: `pip install -r requirements.txt` (from this skill's folder). Installs `torch`, `transformers>=4.48`, `safetensors` and `pypdf`.
- The first run downloads the base model `answerdotai/ModernBERT-base` from Hugging Face (about 600 MB) into the local Hugging Face cache. It needs internet once and works offline afterwards.
- Runs on CPU. A GPU is used automatically if PyTorch can see one. On CPU, expect a few seconds per page.
- No API keys and no paid tool calls.

## How to run

All commands run from this skill's folder.

```bash
# One or more files (PDF, TXT, MD)
python scripts/classify.py path/to/report.pdf path/to/notes.txt

# A passage of text
python scripts/classify.py --text "The delivery was late again and nobody answers my emails."

# Long document: also show the label of each chunk
python scripts/classify.py path/to/report.pdf --per-chunk
```

Output is one JSON line per input:

```json
{"input": "report.pdf", "label": "Sad", "scores": {"Aggressive": 2.1, "Fear": 9.8, "Happy": 4.0, "Neutral": 21.3, "Sad": 62.8}, "chunks": 3, "tokens": 3912}
```

- `label`: the dominant emotion of the whole input.
- `scores`: percentage per label, summing to 100.
- `chunks`: inputs longer than 512 tokens (roughly 350–400 words) are split into chunks. Each chunk is scored, and the document score is the average weighted by chunk length.
- `per_chunk` (with `--per-chunk`): label and confidence for each chunk, in document order. Use it to point the user to the emotional parts of a long document.
- On failure the line has an `error` field instead (file not found, unreadable PDF, or no extractable text). Exit code is 1 if any input failed.

## How to present results

- Lead with the label and its score, then mention any other label above about 20%. Mixed documents are common.
- If the top score is below about 50%, say the document's emotion is mixed or unclear rather than stating the label as fact.
- If the result is an `error` about no extractable text, the PDF is probably scanned images. Tell the user it needs OCR first.
- For many files, give a table: file, label, top score.

## Limits

- English only. The model was trained on English text.
- Only these five labels. It does not detect sarcasm (sarcastic praise usually comes out as Happy), and it does not separate anger from disgust or joy from love.
- Very short inputs (under about 15 words, such as a one-line message) are unreliable, and the model can still report a high score on them. Say so instead of trusting the label.
- High scores are not proof. The model is often over 90% confident even when it is wrong, so for anything important, read the text as well.
- Text is lower-cased and punctuation is removed before scoring, as in training, so emoji and punctuation do not count.
- It labels the emotion of the writing, not the facts. A calm report about a sad event can come out Neutral.
- Accuracy: 86.4% on held-out human-written text, and 97.8% on held-out formal document passages. Real documents that mix emotions will score lower, so show the full `scores` when the top label is below about 60%. Details are in `model/EVALUATION.md`.

## Files

- `scripts/classify.py`: the command-line classifier. It can also be imported (`EmotionClassifier().classify(text)`).
- `model/lora.safetensors`: the fine-tuning (LoRA) weights for the ModernBERT encoder, about 13 MB. They are merged into the public base model when the script loads, so no extra library is needed.
- `model/head.safetensors`: the trained classification head (about 0.8 MB).
- `model/config.json`: base model name, label order, chunk length and LoRA settings.
- `model/EVALUATION.md`: test results.
