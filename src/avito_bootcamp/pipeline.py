"""R6_base inference pipeline."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from gliner import GLiNER
from torch import nn
from transformers import AutoModel, AutoTokenizer

NONE = "NONE"
VERTICALS = ("Goods", "Transport", "Realty", "Services")
FEATURES = [
    "is_none",
    "score",
    "mean_score",
    "score_rank",
    "score_gap",
    "window_count",
    "repeat_text",
    "span_chars",
    "has_digits",
    "log_amount",
    "parse_ok",
    "explicit_unit",
    "amount_rank",
    "amount_ratio",
    "is_max_amount",
    "candidate_pos",
    "message_pos",
    "message_idx_log",
    "char_pos",
    "span_pos_in_message",
    "n_candidates",
    "n_unique",
    "n_messages",
    "n_windows",
    "log_tokens",
    "long",
    "top_score",
    "second_score",
    "top_gap",
    "max_score_count",
    *(f"vertical_{vertical}" for vertical in VERTICALS),
]


class RankingHead(nn.Module):
    def __init__(self, embedding_dim: int, kind: str = "transformer") -> None:
        super().__init__()
        self.kind = kind
        self.emb = nn.Sequential(
            nn.LayerNorm(embedding_dim),
            nn.Linear(embedding_dim, 96),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(96 + len(FEATURES), 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.15),
        )
        self.none = nn.Parameter(torch.zeros(128))
        if kind == "transformer":
            self.seq = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    128,
                    4,
                    256,
                    0.15,
                    batch_first=True,
                    norm_first=True,
                    activation="gelu",
                ),
                2,
                enable_nested_tensor=False,
            )
        elif kind != "mlp":
            raise ValueError(f"Unsupported ranking head: {kind}")
        self.out = nn.Sequential(
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        embeddings: torch.Tensor,
        features: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.proj(
            torch.cat((self.emb(embeddings.float()), features.float()), dim=-1)
        )
        hidden = hidden + features[..., 0:1] * self.none
        if self.kind == "transformer":
            hidden = self.seq(hidden, src_key_padding_mask=~mask)
        logits = self.out(hidden).squeeze(-1)
        return logits.float().masked_fill(~mask, -torch.inf)


class CrossRanker(nn.Module):
    def __init__(
        self,
        tokenizer,
        encoder_id: str = "cointegrated/rubert-tiny2",
    ) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_id)
        self.encoder.resize_token_embeddings(len(tokenizer), mean_resizing=False)
        self.dim = 2 * int(self.encoder.config.hidden_size)
        self.rank = RankingHead(self.dim, kind="transformer")

    def encode(self, sequences, device: torch.device) -> torch.Tensor:
        blocks = []
        for sequence, start, end in sequences:
            encoded = self.encoder(
                input_ids=sequence.unsqueeze(0).to(device),
                attention_mask=torch.ones_like(sequence).unsqueeze(0).to(device),
            ).last_hidden_state
            span = encoded[:, start:end].float().mean(dim=1)
            blocks.append(torch.cat((encoded[:, 0].float(), span), dim=-1))
        if not blocks:
            return torch.empty((0, self.dim), device=device)
        return torch.cat(blocks, dim=0)

    def forward(
        self,
        embeddings: torch.Tensor,
        features: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.rank(embeddings, features, mask)


def load_data(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8",
    )
    required = {"chat_id", "vertical", "payload"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return frame


def render(vertical: str, payload: str) -> tuple[str, list[tuple[int, int]]]:
    messages = json.loads(payload)
    text = f"Категория: {vertical}\n"
    buyer_spans = []

    for message in messages:
        text += "Покупатель: " if message["side"] is False else "Продавец: "
        start = len(text)
        text += message["text"]
        end = len(text)
        if message["side"] is False:
            buyer_spans.append((start, end))
        text += "\n"

    return text, buyer_spans


def merge_candidates(items: list[dict]) -> list[dict]:
    unique = {}
    for candidate in items:
        key = (
            candidate["start"],
            candidate["end"],
            candidate["text"],
        )
        if key not in unique or candidate["score"] > unique[key]["score"]:
            unique[key] = candidate
    return sorted(unique.values(), key=lambda candidate: candidate["start"])


def aggregate(texts: list[str], logits: list[float]) -> tuple[str, float]:
    values = np.asarray(logits, dtype=float)
    probabilities = np.exp(values - values.max())
    probabilities /= probabilities.sum()

    totals = defaultdict(float)
    for text, probability in zip(texts, probabilities):
        totals[text] += probability

    candidates = {text: score for text, score in totals.items() if text != NONE}
    if not candidates:
        return NONE, 0.0

    answer = max(candidates, key=candidates.get)
    return answer, float(candidates[answer])


class Pipeline:
    def __init__(self, artifacts: str | Path = ".", device: str | None = None) -> None:
        self.root = Path(artifacts)
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.extractor = GLiNER.from_pretrained(
            str(self.root / "extractor_checkpoint")
        ).to(self.device)
        self.extractor.eval()

        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.root / "cross_tokenizer"),
            use_fast=True,
        )
        checkpoint = torch.load(
            self.root / "R6_base.pt",
            map_location=self.device,
            weights_only=True,
        )
        if checkpoint.get("context") != "C3" or checkpoint.get("kind") != "transformer":
            raise ValueError("R6_base.pt does not match the experiment 12 R6_base model")
        self.model = CrossRanker(self.tokenizer).to(self.device)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.thresholds = json.loads(
            (self.root / "R6_base_thresholds.json").read_text(encoding="utf-8")
        )

    def predict(self, frame: pd.DataFrame) -> list[str]:
        raise NotImplementedError(
            "Inference feature construction must be ported from experiment 12."
        )

    def predict_csv(
        self,
        input_path: str | Path,
        output_path: str | Path,
    ) -> None:
        frame = load_data(input_path)
        predictions = self.predict(frame)
        result = pd.DataFrame(
            {
                "chat_id": frame["chat_id"],
                "target_price": predictions,
            }
        )
        result.to_csv(output_path, index=False, encoding="utf-8")
