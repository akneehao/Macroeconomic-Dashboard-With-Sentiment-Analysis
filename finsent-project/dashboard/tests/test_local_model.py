"""The dashboard loads a model saved by `src/train.py --save_model` (tiny random BERT, no download)."""
import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from macrodesk import sentiment  # noqa: E402


def save_like_train_py(folder):
    """Write the same files as save_model() in src/train.py: encoder + tokenizer, head weights, finsent.json."""
    from transformers import BertConfig, BertModel, BertTokenizerFast

    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "profit", "rose", "fell", "loss", "the", "bank", "."]
    (folder / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(folder / "vocab.txt"))
    config = BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                        intermediate_size=32, max_position_embeddings=64)
    torch.manual_seed(0)
    encoder = BertModel(config, add_pooling_layer=False)
    head = torch.nn.Linear(16, 3)
    encoder.save_pretrained(folder)
    tokenizer.save_pretrained(folder)
    torch.save(head.state_dict(), folder / "finsent_head.pt")
    info = {"labels": ["negative", "neutral", "positive"], "pooling": "mean", "max_tokens": 128,
            "description": "test model"}
    (folder / "finsent.json").write_text(json.dumps(info), encoding="utf-8")
    return encoder, head, tokenizer


def test_local_model_round_trip(tmp_path):
    encoder, head, tokenizer = save_like_train_py(tmp_path)
    model = sentiment.SentimentModel(f"{sentiment.LOCAL_PREFIX}{tmp_path}")
    probs = model.predict(["the bank profit rose .", "loss fell"])
    assert probs.shape == (2, 3)
    assert probs.sum(axis=1) == pytest.approx([1.0, 1.0], abs=1e-5)

    # Same maths as SentimentClassifier.forward in src/train.py: mean-pool the tokens, then the head.
    enc = tokenizer(["the bank profit rose ."], return_tensors="pt")
    with torch.no_grad():
        hidden = encoder.eval()(**enc).last_hidden_state
        expected = torch.softmax(head(hidden.mean(dim=1)), dim=-1).numpy()
    assert probs[0] == pytest.approx(expected[0], abs=1e-5)
