from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

def _default_data_dir() -> Path:
    try:
        return Path(__file__).resolve().parent.parent / "data"
    except NameError:  # bundled Colab / exec without __file__
        return Path("data")


DATA_DIR = _default_data_dir()


def _read_split_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Нет файла {path}. Положите train.csv, val.csv, test.csv в папку data на Colab "
            f"(например /content/data)."
        )
    size = path.stat().st_size
    if size < 500:
        raise ValueError(
            f"Файл {path.name} слишком маленький ({size} байт) — похоже, загрузка оборвалась. "
            "Перезалейте полный CSV с диска (zip папки data/ надёжнее, чем по одному файлу)."
        )
    kwargs = dict(dtype={"chat_id": str, "target": str}, keep_default_na=False)
    last_err: Exception | None = None
    for enc in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            return pd.read_csv(path, encoding=enc, **kwargs)
        except UnicodeDecodeError as e:
            last_err = e
    try:
        return pd.read_csv(path, encoding="utf-8", encoding_errors="replace", **kwargs)
    except TypeError:
        pass
    msg = f"Не удалось прочитать {path.name} (UTF-8/cp1251). Перезалейте полный CSV с диска."
    raise UnicodeDecodeError(
        "utf-8",
        path.read_bytes()[:80],
        0,
        1,
        msg,
    ) from last_err


def load(split: str, data_dir: Path | str | None = None) -> pd.DataFrame:
    """train | val | test -> DataFrame[chat_id, vertical, payload, (target), dialog].

    chat_id читается строкой, чтобы не потерять ведущие нули.
    """
    base = Path(data_dir) if data_dir is not None else DATA_DIR
    df = _read_split_csv(base / f"{split}.csv")
    df["chat_id"] = df["chat_id"].astype(str)
    df["dialog"] = df["payload"].map(json.loads)
    return df
