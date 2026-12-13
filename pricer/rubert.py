"""RuBERT-классификатор кандидатов: текст = контекст [SEP] кандидат.

Модель по умолчанию - cointegrated/rubert-tiny2 (быстро на ноутбучной GPU).
Обучение с GroupKFold по chat_id для честного OOF; финальная модель - на всём train.
"""
from __future__ import annotations

import os

# не тянем remote CUDA-kernels (на Windows часто падает на trust_remote_code)
os.environ.setdefault("TRANSFORMERS_NO_KERNELS", "1")
os.environ.setdefault("KERNELS_TRUST_REMOTE_CODE", "1")

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

DEFAULT_MODEL = "cointegrated/rubert-tiny2"


class _CandDS(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=160):
        self.texts = list(texts)
        self.labels = None if labels is None else list(labels)
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        enc = self.tok(
            self.texts[i], truncation=True, max_length=self.max_len,
            padding="max_length", return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[i], dtype=torch.float)
        return item


class _Clf(nn.Module):
    def __init__(self, name: str):
        super().__init__()
        try:
            self.enc = AutoModel.from_pretrained(name, attn_implementation="eager")
        except TypeError:
            self.enc = AutoModel.from_pretrained(name)
        h = self.enc.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(h, 1))

    def forward(self, input_ids, attention_mask, labels=None, **_kw):
        out = self.enc(input_ids=input_ids, attention_mask=attention_mask,
                       token_type_ids=_kw.get("token_type_ids"))
        cls = out.last_hidden_state[:, 0]
        logit = self.head(cls).squeeze(-1)
        loss = None
        if labels is not None:
            w = torch.where(labels > 0.5, torch.full_like(labels, 2.5), torch.ones_like(labels))
            loss = nn.functional.binary_cross_entropy_with_logits(logit, labels, weight=w)
        return {"loss": loss, "logits": logit}


class RuBertCandidateModel:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        max_len: int = 160,
        epochs: int = 2,
        batch_size: int = 64,
        lr: float = 2e-5,
        n_folds: int = 3,
        seed: int = 0,
        device: str | None = None,
    ):
        self.model_name = model_name
        self.max_len = max_len
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.n_folds = n_folds
        self.seed = seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model: _Clf | None = None
        self.oof_proba_: np.ndarray | None = None

    def _train_one(self, texts, labels, eval_texts=None) -> tuple[_Clf, np.ndarray | None]:
        torch.manual_seed(self.seed)
        model = _Clf(self.model_name).to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr)
        dl = DataLoader(
            _CandDS(texts, labels, self.tokenizer, self.max_len),
            batch_size=self.batch_size, shuffle=True,
        )
        model.train()
        for _ in range(self.epochs):
            for batch in dl:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                opt.zero_grad()
                out = model(**batch)
                out["loss"].backward()
                opt.step()
        eval_p = None
        if eval_texts is not None:
            eval_p = self._predict_model(model, eval_texts)
        return model, eval_p

    @torch.no_grad()
    def _predict_model(self, model: _Clf, texts) -> np.ndarray:
        model.eval()
        dl = DataLoader(
            _CandDS(texts, None, self.tokenizer, self.max_len),
            batch_size=self.batch_size * 2, shuffle=False,
        )
        probs = []
        for batch in dl:
            batch = {k: v.to(self.device) for k, v in batch.items()}
            logit = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])["logits"]
            probs.append(torch.sigmoid(logit).cpu().numpy())
        return np.concatenate(probs)

    def fit(self, frame: pd.DataFrame, make_oof: bool = True) -> "RuBertCandidateModel":
        texts = frame.bert_text.values
        y = frame.label.values.astype(float)
        groups = frame.chat_id.values
        oof = np.zeros(len(frame))
        if make_oof and self.n_folds >= 2:
            gkf = GroupKFold(self.n_folds)
            for fold, (tr, va) in enumerate(gkf.split(texts, y, groups=groups), 1):
                print(f"  RuBERT fold {fold}/{self.n_folds} (train={len(tr)}, val={len(va)})...")
                _, p = self._train_one(texts[tr], y[tr], texts[va])
                oof[va] = p
            self.oof_proba_ = oof
        print("  RuBERT финальное обучение на всём train...")
        self.model, _ = self._train_one(texts, y)
        return self

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        assert self.model is not None
        return self._predict_model(self.model, frame.bert_text.values)
