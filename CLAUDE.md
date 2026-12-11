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

# Sentiment model training. Run from inside src/: its modules import each other by bare name.
# Needs a GPU in practice. It OVERWRITES skill/document-emotion-classifier/model/.
cd sentiment_model_training/src && python main.py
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

**Sentiment flow.** `POST /sentiment/` → `sentiment/text_extraction.get_sentiment` (pypdf text extraction) → `EmotionClassifier.classify` from `skill/document-emotion-classifier/scripts/classify.py`. The backend imports the skill's script via `sys.path`, so the app and the published skill share one implementation: change it there. Text over 1,500 tokens is split into chunks and the probabilities are averaged, weighted by chunk length. The endpoint returns `{label, scores, chunks, tokens}`, or 422 when the PDF has no extractable text.

**Model artifact (`skill/document-emotion-classifier/model/`).** Only the classifier head is stored (`head.safetensors`, ~0.8 MB) plus `config.json` (base model, label order, max length). The ModernBERT encoder was frozen in training and is bit-identical to the public `answerdotai/ModernBERT-base`, so it is downloaded rather than shipped. Label order in `config.json` must match the alphabetical `LabelEncoder` order used in training. The original full-model dill pickle (outside the repo) was compiled on a GPU (`reference_compile=True`) and segfaults on a Windows CPU. Don't go back to it.

**Frontend (`app.py`).** Streamlit session state drives a small state machine: upload → pick "Sentiment" or "Chatbot" → close and return to the choice. The upload is sent to `/process_pdf` once. Sentiment mode sends the file to `/sentiment/` once and caches the result in session state.

**Training (`sentiment_model_training/src`).**
- Model: `ModernBertClassifier`, a frozen `answerdotai/ModernBERT-base` encoder with a 2-layer MLP head on the CLS token.
- `train.py` saves only the head plus `config.json` into the skill's `model/` folder. `classify.py` rebuilds the same head architecture, so keep `model.py` and `classify.py` in sync.
- Text cleaning (lower-case, strip non-alphanumerics) is duplicated in `preprocessing.py` and `classify.py`. They must match.

## Known limitations

- **Accuracy on documents.** 80.7% on the held-out split (mostly social-media text), but only 15/25 on formal document-style passages: Fear is almost always predicted as Sad. Numbers are in `skill/document-emotion-classifier/model/EVALUATION.md`. Check any model change against document-style text, not only the held-out split.
- **`[CLS]` must be added by hand** in `classify.py`. `build_inputs_with_special_tokens` is a no-op on this fast tokenizer, and without `[CLS]` at position 0 the head reads the wrong token and accuracy drops to about chance.
- **Single global retriever.** One PDF for all users at a time.
- **Chroma cache keyed by filename** (see RAG flow).
