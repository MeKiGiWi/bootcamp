"""R6_base inference pipeline."""

from __future__ import annotations

import json
from types import SimpleNamespace
from pathlib import Path

import pandas as pd
import torch
from gliner import GLiNER
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .candidates import (
    NONE, VERTICALS, CandidateBuilder, grouped_prediction, make_features,
    model_fingerprint,
)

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
        self.encoder = AutoModel.from_config(AutoConfig.from_pretrained(encoder_id))
        self.encoder.resize_token_embeddings(len(tokenizer), mean_resizing=False)
        self.pad_id = tokenizer.pad_token_id
        self.dim = 2 * int(self.encoder.config.hidden_size)
        self.rank = RankingHead(self.dim, kind="transformer")

    def encode(self, sequences, device: torch.device) -> torch.Tensor:
        blocks = []
        for offset in range(0, len(sequences), 16):
            group = sequences[offset:offset + 16]
            shape = (len(group), max(len(seq) for seq, _, _ in group))
            ids = torch.full(shape, self.pad_id, dtype=torch.long)
            mask = torch.zeros_like(ids)
            spans = torch.zeros_like(ids, dtype=torch.bool)
            for i, (seq, start, end) in enumerate(group):
                ids[i, :len(seq)] = torch.tensor(seq)
                mask[i, :len(seq)] = 1
                spans[i, start:end] = True
            hidden = self.encoder(
                input_ids=ids.to(device), attention_mask=mask.to(device)
            ).last_hidden_state.float()
            spans = spans.to(device).unsqueeze(-1)
            pooled = (hidden * spans).sum(1) / spans.sum(1).clamp_min(1)
            blocks.append(torch.cat((hidden[:, 0], pooled), dim=-1))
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
    if not frame["chat_id"].is_unique or frame["chat_id"].eq("").any():
        raise ValueError("chat_id must be unique and nonempty")
    if not frame["vertical"].isin(VERTICALS).all():
        raise ValueError("Unknown vertical in input CSV")
    return frame



class Pipeline:
    def __init__(self, artifacts: str | Path = ".", device: str | None = None):
        root = Path(artifacts).resolve()
        required = (
            "R6_base.pt", "R6_base_thresholds.json",
            "gliner_config.json", "pytorch_model.bin",
        )
        missing = [name for name in required if not (root / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing artifacts in {root}: {', '.join(missing)}")

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        checkpoint = torch.load(root / "R6_base.pt", map_location="cpu", weights_only=True)
        if (
            checkpoint.get("context") != "C3"
            or checkpoint.get("kind") != "transformer"
            or checkpoint.get("feature_names") != FEATURES
        ):
            raise ValueError("R6_base.pt does not match the experiment 12 ranker")
        self.thresholds = {
            k: float(v) for k, v in json.loads(
                (root / "R6_base_thresholds.json").read_text(encoding="utf-8")
            ).items()
        }
        if set(self.thresholds) != set(VERTICALS):
            raise ValueError("Thresholds must cover all four verticals")

        extractor = GLiNER.from_pretrained(str(root))
        if model_fingerprint(extractor) != checkpoint["weights_id"]:
            raise ValueError("GLiNER weights do not match R6_base.pt")
        encoder_id = checkpoint["encoder_id"]
        tokenizer = AutoTokenizer.from_pretrained(encoder_id, use_fast=True)
        tokenizer.add_special_tokens(
            {"additional_special_tokens": ["[CAND]", "[/CAND]"]}
        )
        self.builder = CandidateBuilder(extractor.to(self.device).eval(), tokenizer, self.device)
        self.model = CrossRanker(tokenizer, encoder_id)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, frame: pd.DataFrame) -> list[str]:
        predictions = []
        rows = frame[["chat_id", "vertical", "payload"]]
        for offset in range(0, len(rows), 8):
            group = list(rows.iloc[offset:offset + 8].itertuples(index=False))
            windows = []
            stats = []
            for row in group:
                items, stat = self.builder.make_windows(row)
                windows.extend(items)
                stats.append(SimpleNamespace(**stat))
            pools = self.builder.extract_pool(windows)
            for row, stat in zip(group, stats):
                candidates = pools.get(row.chat_id, [])
                if not candidates:
                    predictions.append(NONE)
                    continue
                info = self.builder.dialogue_info(row)
                features = make_features(row, info, candidates, stat).to(self.device)
                sequences = []
                for candidate in candidates:
                    bounds = self.builder.context_bounds(info, candidate, "C3")
                    sequence, _ = self.builder.encode_cross(info, candidate, bounds, "C3")
                    sequences.append(sequence)
                with torch.autocast(
                    device_type=self.device.type, dtype=torch.float16,
                    enabled=self.device.type == "cuda",
                ):
                    embeddings = self.model.encode(sequences, self.device)
                    embeddings = torch.cat(
                        (embeddings, embeddings.new_zeros((1, self.model.dim)))
                    )
                    mask = torch.ones((1, len(features)), dtype=torch.bool, device=self.device)
                    logits = self.model(embeddings.unsqueeze(0), features.unsqueeze(0), mask)
                texts = [q["text"] for q in candidates] + [NONE]
                best, score, _ = grouped_prediction(texts, logits[0].cpu())
                predictions.append(best if score >= self.thresholds[row.vertical] else NONE)
        return predictions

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
