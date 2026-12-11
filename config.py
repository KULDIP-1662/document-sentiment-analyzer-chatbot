from pathlib import Path

EMBEDDING_MODEL = 'nomic-ai/modernbert-embed-base'
GENERATION_MODEL = 'gemini-2.0-flash'
# Trained classifier head (safetensors) + config; the ModernBERT encoder is downloaded from Hugging Face.
SENTIMENT_MODEL_DIR = Path(__file__).resolve().parent / 'skill' / 'document-emotion-classifier' / 'model'
BACKEND_URL = "http://127.0.0.1:7000"
