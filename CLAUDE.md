# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A PDF assistant with two features: a RAG chatbot that answers questions about an uploaded PDF (LangChain + Chroma + Gemini), and a 5-class emotion classifier for the PDF's full text (a fine-tuned ModernBERT model). A FastAPI backend does the work; a Streamlit frontend calls it over HTTP.

## Running

```bash
pip install -r requirements.txt

# Backend (FastAPI on 127.0.0.1:7000). Run from the repo root: modules use flat imports.
python api.py

# Frontend (Streamlit). It reads the backend address from config.BACKEND_URL.
streamlit run app.py

# Agent skill CLI (same classifier the backend uses)
python skill/document-emotion-classifier/scripts/classify.py some.pdf --per-chunk
python skill/document-emotion-classifier/scripts/classify.py --text "some passage"

# Sentiment model training (v2). Run from inside src/: its modules import each other by bare name.
cd sentiment_model_training/src
python build_dataset.py --base <original selected_data.csv>   # rebuilds train_v2.csv + test CSVs
python train_lora.py --out <dir>          # GPU needed; default --out OVERWRITES the shipped model
python train_lora.py --limit 300 --epochs 1 --max-length 64 --out <tmp>   # CPU smoke test
python evaluate_skill.py --model-dir <dir>   # scores a model on all three fixed test sets
# One-click GPU run: open sentiment_model_training/train_v2_colab.ipynb in Colab (T4), Run all.
```

The repo has no tests, linter or build step.

Setup the app needs:
- `.env` in the repo root with `GOOGLE_API_KEY` (`chat.py` loads it and sets it in `os.environ`).
- First start downloads `answerdotai/ModernBERT-base` (sentiment encoder) and `nomic-ai/modernbert-embed-base` (RAG embeddings) from Hugging Face.

## Architecture

**Backend state (`api.py`).** The embedding model, Gemini LLM and sentiment classifier are all loaded once, at import. The current PDF's retriever lives in one global, `app.state.retriever`: the server handles one PDF at a time, and a new upload replaces it for every client. `/chat/` returns 400 until a PDF has been processed.

**RAG flow.**
- `POST /process_pdf` → `pdf_processing.load_pdf`: loads the PDF with PyPDFLoader and splits it into chunks of 1000 characters with 100 overlap. It embeds them with `nomic-ai/modernbert-embed-base` and stores them in Chroma, persisted under `Chroma_db/<filename>/`.
  - **The cache key is the filename alone.** If that directory already has content, the stored index is reused and the uploaded bytes are ignored. A changed PDF uploaded under the same name keeps the old index.
  - The cached path returns `as_retriever()` with default k; a fresh build uses `k=5`.
- `POST /chat/` → `chat.ChatbotLogic.query`: builds a history-aware retriever (it rewrites the question into a standalone one with `CONTEXTUALIZE_Q_SYSTEM_PROMPT`), then a stuff-documents chain with `SYSTEM_PROMPT`. Both prompts are in `PromptTemplate.py`.
  - The chains are rebuilt on every request.
  - Chat history arrives as `[[user, assistant], ...]` and is converted to `HumanMessage`/`AIMessage`.

**Sentiment flow.** `POST /sentiment/` → `sentiment/text_extraction.get_sentiment` (pypdf text extraction) → `EmotionClassifier.classify` from `skill/document-emotion-classifier/scripts/classify.py`. The backend imports the skill's script via `sys.path`, so the app and the published skill share one implementation: change it there. Text longer than `max_length` in `config.json` (512 for v2) is split into chunks and the probabilities are averaged, weighted by chunk length. The endpoint returns `{label, scores, chunks, tokens}`, or 422 when the PDF has no extractable text.

**Model artifact (`skill/document-emotion-classifier/model/`).** v2 ships `head.safetensors` (~0.8 MB), `lora.safetensors` (~13 MB, LoRA A/B matrices for the encoder's `Wqkv`/`Wo`/`Wi` layers) and `config.json` (base model, label order, `max_length`, `pooling`, LoRA `r`/`alpha`). The public `answerdotai/ModernBERT-base` is downloaded; `classify.py` merges the LoRA deltas into it at load time (`W += alpha/r * B @ A`), so inference needs no `peft`. A config without a `lora` key loads as a frozen-encoder model (v1 format). Label order must be alphabetical, matching training. Load the encoder with `reference_compile=False`: the old v1 dill pickle (outside the repo) had it on and segfaults on a Windows CPU.

**Frontend (`app.py`).** Streamlit session state drives a small state machine: upload → pick "Sentiment" or "Chatbot" → close and return to the choice. The upload is sent to `/process_pdf` once. Sentiment mode sends the file to `/sentiment/` once and caches the result in session state.

**Training (`sentiment_model_training/src`).**
- v2 (current): `train_lora.py`, ModernBERT-base + LoRA (r=16) + 2-layer MLP head, mean pooling, max length 512, 4 epochs, fp16, formal rows repeated twice per epoch. It keeps the epoch with the best validation macro-F1. `classify.py` rebuilds the same head and pooling, so keep the two in sync.
- Data: `build_dataset.py` takes the original ~9.9k-row dataset (outside the repo), removes the exact v1 test split, and adds 85% of the 1,500 formal passages in `data/formal/` (written with AI subagents, 300 per label). Fixed test sets that must never enter training: `test_original.csv` (1,485), `test_formal.csv` (225), `test_probe.csv` (25).
- v1 (legacy): `main.py`/`train.py`/`model.py`, a frozen encoder with a CLS-token head.
- Text cleaning (lower-case, strip non-alphanumerics) is duplicated in `preprocessing.py` and `classify.py`. They must match.

## Known limitations

- **Accuracy.** v2: 86.4% on the human-written held-out split, 97.8% on formal passages, 25/25 on the probe set (v1: 80.7%, 41.3%, 15/25). The formal and probe sets were AI-written, so real documents will score lower than 97.8%. Numbers are in `skill/document-emotion-classifier/model/EVALUATION.md`. Score every model change with `evaluate_skill.py` on all three sets.
- **`[CLS]` must be added by hand** in `classify.py`. `build_inputs_with_special_tokens` is a no-op on this fast tokenizer, and without `[CLS]` at position 0 the head reads the wrong token and accuracy drops to about chance.
- **Single global retriever.** One PDF for all users at a time.
- **Chroma cache keyed by filename** (see RAG flow).
