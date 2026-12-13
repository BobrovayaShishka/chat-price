"""Собрать answer.csv: Extractor v2, LR+GBM, RuBERT-tiny2, blend 0.5/0.5.

Конфигурация с val Exact Match 0.9478: threshold=0.5, mode=argmax.
Correction, semantic hard filtering и поздние эксперименты не используются.

    python make_answer.py --data-dir ./data --output answer.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


_configure_stdio()

from pricer.data import load
from pricer.features import build_frame
from pricer.model import CandidateModel
from pricer.rules import NONE, decide

SEED = 0
THRESHOLD = 0.5
MODE = "argmax"
W_GBM = 0.5
RUBERT_EPOCHS = 2


def set_seeds(seed: int = SEED) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def price_or_none(value) -> str:
    if value is None:
        return NONE
    if isinstance(value, float) and value != value:
        return NONE
    text = value if isinstance(value, str) else str(value)
    if text.strip() == "" or text.strip().lower() == "nan":
        return NONE
    return text


def predictions(test_ids: list[str], test_f, proba) -> list[tuple[str, str]]:
    chosen = decide(test_f, proba, THRESHOLD, MODE) if len(test_f) else {}
    return [(chat_id, price_or_none(chosen.get(chat_id, NONE))) for chat_id in test_ids]


def write_answer(path: Path, rows: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(rows)


def check_answer(path: Path, test_ids: list[str], rows: list[tuple[str, str]]) -> None:
    if len(rows) != len(test_ids):
        raise SystemExit("число строк не совпадает с test.csv")
    ids = [chat_id for chat_id, _ in rows]
    if ids != test_ids:
        raise SystemExit("chat_id не совпадают с test.csv")
    if len(set(ids)) != len(ids):
        raise SystemExit("дубликаты chat_id")
    for _, price in rows:
        if not isinstance(price, str) or price.strip() == "" or price.strip().lower() == "nan":
            raise SystemExit("пустой target_price")

    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ["chat_id", "target_price"]:
            raise SystemExit(f"неверный заголовок CSV: {reader.fieldnames}")
        loaded = [(row["chat_id"], row["target_price"]) for row in reader]
    if loaded != rows:
        raise SystemExit("answer.csv не совпадает с предсказаниями после чтения")


def main() -> None:
    ap = argparse.ArgumentParser(description="Обучить blend и записать answer.csv")
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--output", type=Path, default=Path("answer.csv"))
    args = ap.parse_args()

    data_dir = args.data_dir
    for split in ("train", "val", "test"):
        path = data_dir / f"{split}.csv"
        if not path.is_file():
            raise SystemExit(f"нет файла {path}")

    print("Загрузка данных...")
    train = load("train", data_dir)
    val = load("val", data_dir)
    test = load("test", data_dir)
    test_ids = test.chat_id.tolist()
    print(f"  train: {len(train)}, val: {len(val)}, test: {len(test)}")

    print("Извлечение кандидатов...")
    train_f = build_frame(train, soft_offer=False)
    test_f = build_frame(test, soft_offer=False)
    print(f"  train: {len(train_f)} кандидатов, test: {len(test_f)} кандидатов")
    if len(train_f) == 0:
        raise SystemExit("нет кандидатов в train")

    if len(test_f) == 0:
        preds = [(chat_id, NONE) for chat_id in test_ids]
    else:
        set_seeds(SEED)
        print("Обучение LR+GBM...")
        gbm = CandidateModel(seed=SEED, soft_offer=False, hard_neg=False).fit(train_f)
        p_gbm = gbm.predict_proba(test_f)

        import torch
        from pricer.rubert import RuBertCandidateModel

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Обучение RuBERT ({device})...")
        rubert = RuBertCandidateModel(epochs=RUBERT_EPOCHS, seed=SEED)
        rubert.fit(train_f, make_oof=False)
        p_rb = rubert.predict_proba(test_f)

        print("Ансамбль и выбор цены...")
        proba = W_GBM * p_gbm + (1.0 - W_GBM) * p_rb
        preds = predictions(test_ids, test_f, proba)

    out = args.output
    write_answer(out, preds)
    check_answer(out, test_ids, preds)
    print(f"Готово: {out.resolve()}")


if __name__ == "__main__":
    main()
