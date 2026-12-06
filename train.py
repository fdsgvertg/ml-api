"""
Train a simple sentiment classifier offline and save the model.
Flow: Dataset → Train → Saved model
"""

import json
import re
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Reproducibility
torch.manual_seed(42)

# ---------------------------------------------------------------------------
# 1. Dataset (small hand-curated + synthetic for demo; replace with real data)
# ---------------------------------------------------------------------------
POSITIVE = [
    "I love this product, it is amazing and works perfectly",
    "Excellent quality, highly recommend to everyone",
    "Fantastic experience, will buy again for sure",
    "This is the best thing I have ever purchased",
    "Absolutely wonderful, exceeded all my expectations",
    "Great service and fast delivery, very happy",
    "Outstanding performance, five stars easily",
    "I am so pleased with this purchase, thank you",
    "Brilliant design and very user friendly",
    "Perfect in every way, pure satisfaction",
    "Loved it, works like a charm every time",
    "Superb quality and excellent customer support",
    "This made my day, truly delightful product",
    "Incredible value for money, highly satisfied",
    "Best decision ever, no regrets at all",
]

NEGATIVE = [
    "Terrible product, completely useless and broken",
    "Worst experience, do not buy this garbage",
    "Horrible quality, fell apart after one day",
    "Very disappointed, waste of money and time",
    "Awful service, never ordering from here again",
    "This is a complete scam, avoid at all costs",
    "Poor performance, lags and freezes constantly",
    "I hate it, total regret purchasing this",
    "Cheap materials, looks and feels terrible",
    "Not worth the price, extremely poor value",
    "Broken on arrival, customer support ignored me",
    "Frustrating to use, constant problems daily",
    "Disappointing results, expected much better",
    "Useless junk, threw it away immediately",
    "Bad quality control, defects everywhere",
]

texts = POSITIVE + NEGATIVE
labels = [1] * len(POSITIVE) + [0] * len(NEGATIVE)  # 1 = positive, 0 = negative


def tokenize(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return [w for w in text.split() if len(w) > 1]


# Build vocabulary from training data
all_tokens = []
for t in texts:
    all_tokens.extend(tokenize(t))

vocab_counter = Counter(all_tokens)
# Keep all words that appear at least once (small demo dataset)
vocab = sorted([w for w, c in vocab_counter.items() if c >= 1])
word2idx = {w: i for i, w in enumerate(vocab)}
vocab_size = len(vocab)
print(f"Vocabulary size: {vocab_size}")


def text_to_bow(text: str) -> torch.Tensor:
    """Bag-of-words vector (counts)."""
    vec = torch.zeros(vocab_size, dtype=torch.float32)
    for token in tokenize(text):
        if token in word2idx:
            vec[word2idx[token]] += 1.0
    return vec


# Prepare tensors
X = torch.stack([text_to_bow(t) for t in texts])
y = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)

# Simple train/val split
n = len(texts)
indices = torch.randperm(n)
train_idx = indices[: int(0.8 * n)]
val_idx = indices[int(0.8 * n) :]

X_train, y_train = X[train_idx], y[train_idx]
X_val, y_val = X[val_idx], y[val_idx]

print(f"Train samples: {len(X_train)}, Val samples: {len(X_val)}")


# ---------------------------------------------------------------------------
# 2. Model definition
# ---------------------------------------------------------------------------
class SentimentClassifier(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear(x)  # logits


model = SentimentClassifier(vocab_size)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

# ---------------------------------------------------------------------------
# 3. Training loop
# ---------------------------------------------------------------------------
EPOCHS = 150
batch_size = 8
train_loader = DataLoader(
    TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True
)

print("\nTraining...")
for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    for xb, yb in train_loader:
        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(xb)

    avg_loss = total_loss / len(X_train)

    # Validation accuracy
    model.eval()
    with torch.no_grad():
        val_logits = model(X_val)
        val_preds = (torch.sigmoid(val_logits) > 0.5).float()
        val_acc = (val_preds == y_val).float().mean().item()

    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch {epoch:3d} | loss={avg_loss:.4f} | val_acc={val_acc:.3f}")

# Final metrics on full data
model.eval()
with torch.no_grad():
    logits = model(X)
    probs = torch.sigmoid(logits)
    preds = (probs > 0.5).float()
    acc = (preds == y).float().mean().item()
print(f"\nFinal accuracy on all data: {acc:.3f}")

# ---------------------------------------------------------------------------
# 4. Save model + artifacts
# ---------------------------------------------------------------------------
artifacts_dir = Path("artifacts")
artifacts_dir.mkdir(exist_ok=True)

# Save model weights
torch.save(model.state_dict(), artifacts_dir / "model.pt")

# Save vocabulary and metadata needed for inference
meta = {
    "vocab": vocab,
    "word2idx": word2idx,
    "vocab_size": vocab_size,
    "label_map": {0: "negative", 1: "positive"},
}
with open(artifacts_dir / "meta.json", "w") as f:
    json.dump(meta, f, indent=2)

print(f"\nSaved model → {artifacts_dir / 'model.pt'}")
print(f"Saved meta  → {artifacts_dir / 'meta.json'}")
print("Training complete.")
