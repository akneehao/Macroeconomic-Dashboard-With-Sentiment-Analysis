"""FinBERT financial sentiment (positive / negative / neutral) for headlines and sentences.

Two kinds of model can be loaded:

  - any Hugging Face sequence-classification checkpoint, e.g. ProsusAI/finbert
    (the default) or yiyanghkust/finbert-tone;
  - this project's own fine-tuned model, saved by
        python src/train.py --model finbert --lr 5e-5 --n_labels all --seed 0 --save_model models/finsent-finbert
    which is the research setup: a BERT encoder, the average of its token vectors,
    then one linear layer (see SentimentClassifier in src/train.py).

Models load once per process and run on the GPU when PyTorch can see one.
"""
import json
import os
import threading
from pathlib import Path

# Quieter Hugging Face downloads: no Windows symlink notice, no per-file progress bars in the logs.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import numpy as np
import pandas as pd

from . import PROJECT_ROOT, settings
from .config import LOCAL_MODEL_SUBDIR, SENTIMENT_MODELS

LABELS = ("negative", "neutral", "positive")
MAX_TOKENS = 128          # same as the research code; headlines and sentences are short
LOCAL_MARKER = "finsent_head.pt"
LOCAL_PREFIX = "local:"   # how a local model directory is named in the model picker


def local_model_dir():
    return PROJECT_ROOT / LOCAL_MODEL_SUBDIR


def available_models():
    """{model reference: description}: the .env model, this project's own model if saved, and the defaults."""
    models = dict(SENTIMENT_MODELS)
    configured = settings.sentiment_model()
    if configured not in models and not configured.startswith(LOCAL_PREFIX):
        models = {configured: f"{configured} (from SENTIMENT_MODEL in .env)", **models}
    local = local_model_dir()
    if (local / LOCAL_MARKER).exists():
        info = json.loads((local / "finsent.json").read_text(encoding="utf-8")) if (local / "finsent.json").exists() else {}
        detail = info.get("description", "fine-tuned in this project")
        models = {f"{LOCAL_PREFIX}{LOCAL_MODEL_SUBDIR}": f"Your FinBERT ({detail})", **models}
    return models


class SentimentModel:
    """A loaded sentiment model. predict() returns one row of probabilities per text."""

    def __init__(self, ref):
        import torch
        from transformers import AutoTokenizer
        from transformers.utils import logging as hf_logging

        hf_logging.disable_progress_bar()
        self.ref = ref
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if ref.startswith(LOCAL_PREFIX):
            self._load_local(PROJECT_ROOT / ref[len(LOCAL_PREFIX):])
        else:
            from transformers import AutoModelForSequenceClassification

            self.tokenizer = AutoTokenizer.from_pretrained(ref)
            self.model = AutoModelForSequenceClassification.from_pretrained(ref).to(self.device).eval()
            id2label = self.model.config.id2label
            names = [str(id2label[i]).lower() for i in range(len(id2label))]
            if sorted(names) != sorted(LABELS):
                raise ValueError(f"{ref} predicts {names}, not negative/neutral/positive")
            self.order = [names.index(label) for label in LABELS]   # our label -> model output index
            self.head = None

    def _load_local(self, folder):
        """This project's format: encoder + tokenizer from save_pretrained, head weights in finsent_head.pt."""
        import torch
        from transformers import AutoTokenizer, BertModel

        folder = Path(folder)
        if not (folder / LOCAL_MARKER).exists():
            raise FileNotFoundError(f"No {LOCAL_MARKER} in {folder}; save a model with src/train.py --save_model")
        info = json.loads((folder / "finsent.json").read_text(encoding="utf-8"))
        self.tokenizer = AutoTokenizer.from_pretrained(folder)
        self.model = BertModel.from_pretrained(folder, add_pooling_layer=False).to(self.device).eval()
        self.head = torch.nn.Linear(self.model.config.hidden_size, len(info["labels"]))
        self.head.load_state_dict(torch.load(folder / LOCAL_MARKER, map_location="cpu", weights_only=True))
        self.head.to(self.device).eval()
        self.order = [info["labels"].index(label) for label in LABELS]

    def predict(self, texts, batch_size=32):
        """Probabilities of (negative, neutral, positive) for each text, as an (n, 3) array."""
        import torch

        texts = [str(t) for t in texts]
        out = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                enc = self.tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                                     max_length=MAX_TOKENS, return_tensors="pt").to(self.device)
                if self.head is None:
                    logits = self.model(**enc).logits
                else:   # mean of the token vectors, then the linear head (as in src/train.py)
                    hidden = self.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
                    mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                    logits = self.head((hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9))
                out.append(torch.softmax(logits.float(), dim=-1)[:, self.order].cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, 3))


_models = {}
_lock = threading.Lock()


def get_model(ref=None):
    """Load a model once per process and reuse it (thread-safe). Default: SENTIMENT_MODEL from .env."""
    ref = ref or settings.sentiment_model()
    with _lock:
        if ref not in _models:
            _models[ref] = SentimentModel(ref)
        return _models[ref]


def score_texts(texts, ref=None):
    """FinBERT scores: one row per text with label, the three probabilities and a net score.

    score = P(positive) - P(negative), from -1 to +1.
    """
    texts = [t for t in texts if t and str(t).strip()]
    columns = ["text", "label", *LABELS, "score"]
    if not texts:
        return pd.DataFrame(columns=columns)
    probs = get_model(ref).predict(texts)
    df = pd.DataFrame(probs, columns=list(LABELS))
    df.insert(0, "text", texts)
    df.insert(1, "label", [LABELS[i] for i in probs.argmax(axis=1)])
    df["score"] = df["positive"] - df["negative"]
    return df[columns]


def summarize(scored):
    """Aggregate FinBERT scores: count per label, share positive/negative, and the mean net score."""
    n = len(scored)
    if n == 0:
        return {"n": 0, "net_score": None, "positive": 0, "neutral": 0, "negative": 0}
    counts = scored["label"].value_counts()
    return {
        "n": n,
        "net_score": round(float(scored["score"].mean()), 3),
        **{label: int(counts.get(label, 0)) for label in LABELS},
        "share_positive": round(float(counts.get("positive", 0)) / n, 3),
        "share_negative": round(float(counts.get("negative", 0)) / n, 3),
    }
