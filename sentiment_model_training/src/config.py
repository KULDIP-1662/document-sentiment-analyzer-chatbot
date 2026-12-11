from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]  # repo root

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_LENGTH = 1500
BATCH_SIZE = 64
EPOCHS = 20
MODEL_NAME = "answerdotai/ModernBERT-base"
CHECKPOINT_DIR = "checkpoints"
DATA_PATH = ROOT / "sentiment_model_training" / "data" / "sentiment_data.csv"
# Training writes the head + config here; the backend and the skill both load from this folder.
OUTPUT_DIR = ROOT / "skill" / "document-emotion-classifier" / "model"
