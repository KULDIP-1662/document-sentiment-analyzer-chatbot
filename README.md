<h1 align="center">Document Sentiment Analyzer & Chatbot</h1>

<p align="center">
  <b>An end-to-end PDF intelligence app — emotion classification meets RAG-powered Q&amp;A.</b><br>
  Upload any PDF and either <b>analyze its sentiment</b> with a fine-tuned ModernBERT model, or <b>chat with it</b> through a LangChain RAG pipeline.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black"/>
  <img src="https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white"/>
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white"/>
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white"/>
  <img src="https://img.shields.io/badge/Gemini-8E75B2?style=for-the-badge&logo=googlegemini&logoColor=white"/>
</p>

---

## What it does

| Mode | What you get | How it works |
|---|---|---|
| **Sentiment Analysis** | Classifies the PDF's overall emotion as **Happy · Sad · Fear · Anger · Love** | Fine-tuned **ModernBERT** with a custom PyTorch classification head |
| **Document Chat** | Answers questions grounded in the uploaded PDF, with conversation history | **LangChain RAG** — HuggingFace embeddings → vector retriever → **Gemini** LLM |

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                            Streamlit UI (app.py)                          │
│   PDF Upload  →  Mode Picker  →  Sentiment View   or   Chat View          │
└──────────────────────────────────────────────────────────────────────────┘
                                    │  HTTP (multipart / JSON)
                                    ▼
┌──────────────────────────────────────────────────────────────────────────┐
│                            FastAPI Backend (api.py)                       │
│                                                                          │
│   POST /process_pdf  →  load PDF  →  build LangChain retriever            │
│   POST /sentiment    →  ModernBERT inference  →  emotion label            │
│   POST /chat         →  ChatbotLogic (LangChain RAG + Gemini)             │
└──────────────────────────────────────────────────────────────────────────┘
                                    │
                ┌───────────────────┴────────────────────┐
                ▼                                        ▼
┌────────────────────────────────┐      ┌───────────────────────────────────┐
│   Sentiment Pipeline           │      │   RAG Chat Pipeline               │
│   ───────────────────          │      │   ──────────────────              │
│   • HuggingFace tokenizer      │      │   • PDF loader → chunks           │
│   • ModernBERT + custom head   │      │   • HuggingFace embeddings        │
│   • Fine-tuned on LLM-extended │      │   • In-memory vector retriever    │
│     dataset (Groq-generated    │      │   • LangChain ChatbotLogic        │
│     long-form samples)         │      │   • Gemini for generation         │
│   • dill-serialized model      │      │   • Chat history preserved        │
└────────────────────────────────┘      └───────────────────────────────────┘
```

---

## Project Structure

```
.
├── app.py                                # Streamlit frontend
├── api.py                                # FastAPI backend (sentiment + chat endpoints)
├── chat.py                               # ChatbotLogic — LangChain RAG orchestration
├── pdf_processing.py                     # PDF loader, chunking, embedding, retriever build
├── model_prediction.py                   # Sentiment model inference helpers
├── PromptTemplate.py                     # Prompt design for the RAG chain
├── config.py                             # Model names, endpoints, env config
├── requirements.txt
│
├── sentiment/
│   ├── model_loading.py                  # Loads the fine-tuned ModernBERT artifact
│   ├── text_extraction.py                # Tokenization + sentiment inference
│   └── senti.ipynb                       # Inference experimentation notebook
│
└── sentiment_model_training/             # Full training pipeline (reproducible)
    ├── data/sentiment_data.csv           # Augmented training dataset
    └── src/
        ├── config.py
        ├── dataset.py                    # PyTorch Dataset wrapper
        ├── preprocessing.py
        ├── text_cleaning.py
        ├── model.py                      # ModernBERT + custom classification head
        ├── train.py                      # Training loop
        ├── evaluate.py                   # Metrics & evaluation
        └── main.py                       # Pipeline entry point
```

---

## Tech Stack

| Layer | Tools |
|---|---|
| **Frontend** | Streamlit |
| **Backend** | FastAPI, Uvicorn, Pydantic, CORS middleware |
| **NLP Model** | ModernBERT (HuggingFace Transformers) + custom PyTorch classifier head |
| **LLM** | Google Gemini via `langchain-google-genai` |
| **Embeddings** | HuggingFace embeddings via `langchain-huggingface` |
| **RAG** | LangChain — retrievers, prompt templates, chat history |
| **Training** | PyTorch, HuggingFace Transformers, custom Dataset class |
| **Data Augmentation** | Groq LLM (long-form sample generation for low-resource emotions) |
| **Serialization** | `dill` (full model + custom layers) |

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure environment
Set your API keys (Gemini, Groq) in `config.py` or your environment.

### 3. Start the backend
```bash
uvicorn api:app --reload --port 8000
```

### 4. Start the frontend
```bash
streamlit run app.py
```

Open the Streamlit URL, upload a PDF, and pick **Sentiment** or **Chatbot**.

---

## Engineering Highlights

- **Fine-tuned ModernBERT** with a custom PyTorch head — going beyond out-of-the-box transformers to fit a 5-class emotion taxonomy.
- **LLM-augmented training data** — Groq used to generate long, diverse samples for under-represented emotions, addressing the typical short-text bias of public sentiment datasets.
- **Reproducible training pipeline** — `sentiment_model_training/` contains a self-contained, modular training flow (dataset → preprocessing → model → train → evaluate).
- **Clean two-service architecture** — Streamlit for UX, FastAPI for inference; cleanly separated so either can be swapped.
- **Stateful retriever** — uploaded PDFs are processed once into a LangChain retriever held in app state, so subsequent chat turns are fast.
- **Chat history preserved** — multi-turn conversations work over a single PDF without re-uploading or re-embedding.

---

## Tech Stack Summary

`Python` · `PyTorch` · `HuggingFace Transformers` · `ModernBERT` · `LangChain` · `Google Gemini` · `FastAPI` · `Streamlit` · `Groq` · `RAG`

---

## License

MIT
