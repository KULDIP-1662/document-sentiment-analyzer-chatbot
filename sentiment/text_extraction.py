import io
import sys
from pathlib import Path

from fastapi import UploadFile
from pypdf import PdfReader

# The backend reuses the skill's classifier so both ship exactly the same model code.
_SKILL_SCRIPTS = Path(__file__).resolve().parent.parent / "skill" / "document-emotion-classifier" / "scripts"
sys.path.insert(0, str(_SKILL_SCRIPTS))
from classify import EmotionClassifier  # noqa: E402


def load_classifier(model_dir: Path) -> EmotionClassifier:
    return EmotionClassifier(model_dir=Path(model_dir))


async def get_sentiment(file_object: UploadFile, classifier: EmotionClassifier) -> dict:
    """Returns {"label", "scores", "chunks", "tokens"} or {"error"}."""
    contents = await file_object.read()
    reader = PdfReader(io.BytesIO(contents))
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    return classifier.classify(text)
