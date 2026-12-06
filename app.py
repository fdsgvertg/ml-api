"""
FastAPI REST API that loads the trained sentiment model and serves predictions.
Endpoint: POST /predict  →  { "label": "...", "confidence": 0.xx }
"""

import json
import re
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Model definition (must match train.py)
# ---------------------------------------------------------------------------
class SentimentClassifier(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear(x)


# ---------------------------------------------------------------------------
# Load artifacts at startup
# ---------------------------------------------------------------------------
ARTIFACTS = Path(__file__).parent / "artifacts"
MODEL_PATH = ARTIFACTS / "model.pt"
META_PATH = ARTIFACTS / "meta.json"

if not MODEL_PATH.exists() or not META_PATH.exists():
    raise RuntimeError(
        "Model artifacts not found. Run `python train.py` first to create them."
    )

with open(META_PATH) as f:
    meta = json.load(f)

vocab = meta["vocab"]
word2idx = meta["word2idx"]
vocab_size = meta["vocab_size"]
label_map = {int(k): v for k, v in meta["label_map"].items()}

model = SentimentClassifier(vocab_size)
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
model.eval()


def tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return [w for w in text.split() if len(w) > 1]


def text_to_bow(text: str) -> torch.Tensor:
    vec = torch.zeros(vocab_size, dtype=torch.float32)
    for token in tokenize(text):
        if token in word2idx:
            vec[word2idx[token]] += 1.0
    return vec


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Sentiment Classifier API",
    description="Simple ML model served as a REST API. Train offline → serve live.",
    version="1.0.0",
)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, example="I really love this product!")


class PredictResponse(BaseModel):
    label: str
    confidence: float
    probability_positive: float


@app.get("/")
def root():
    return {
        "message": "Sentiment Classifier API is running",
        "endpoints": {
            "POST /predict": "Send {\"text\": \"...\"} → label + confidence",
            "GET /health": "Health check",
            "GET /docs": "Interactive Swagger UI",
        },
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True, "vocab_size": vocab_size}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="text cannot be empty")

    with torch.no_grad():
        x = text_to_bow(text).unsqueeze(0)  # batch dim
        logit = model(x)
        prob_positive = torch.sigmoid(logit).item()

    # Decision
    if prob_positive >= 0.5:
        label = label_map[1]
        confidence = prob_positive
    else:
        label = label_map[0]
        confidence = 1.0 - prob_positive

    return PredictResponse(
        label=label,
        confidence=round(confidence, 4),
        probability_positive=round(prob_positive, 4),
    )


# Optional: allow running with `python app.py`
if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
