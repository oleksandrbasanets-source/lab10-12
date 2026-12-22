"""Модуль для завантаження, генерації та попереднього очищення експериментальних даних."""

import json
import os
import numpy as np
import pandas as pd


class DataManager:
    """Клас для управління вхідними даними (імпорт CSV/JSON, очищення, валідація)."""

    def __init__(self, filepath: str = "experiment_data.csv"):
        self._filepath = filepath
        self._df = None
        self._x = None
        self._y = None

    @property
    def x(self) -> np.ndarray:
        """Повертає масив значень аргументу x."""
        if self._x is None:
            raise ValueError("Дані ще не завантажено.")
        return self._x

    @property
    def y(self) -> np.ndarray:
        """Повертає масив значень функції y."""
        if self._y is None:
            raise ValueError("Дані ще не завантажено.")
        return self._y

    @property
    def dataframe(self) -> pd.DataFrame:
        """Повертає очищений DataFrame."""
        if self._df is None:
            raise ValueError("Дані ще не завантажено.")
        return self._df

    def generate_sample_csv(self, filepath: str = None) -> str:
        """Генерує демонстраційний CSV-файл експериментальних вимірювань затухаючих коливань."""
        target = filepath or self._filepath
        rng = np.random.default_rng(42)
        x_vals = np.linspace(0.0, 10.0, 25)
        y_true = 4.5 * np.exp(-0.22 * x_vals) * np.cos(1.6 * x_vals + 0.3) + 1.2
        y_noisy = y_true + rng.normal(0.0, 0.12, size=x_vals.shape)

        df = pd.DataFrame({"x": np.round(x_vals, 4), "y": np.round(y_noisy, 4)})
        df.to_csv(target, index=False)
        self._filepath = target
        return target

    def load_data(self, filepath: str = None) -> pd.DataFrame:
        """Завантажує дані з CSV або JSON файлу та виконує їх очищення."""
        target = filepath or self._filepath
        if not os.path.exists(target):
            raise FileNotFoundError(f"Файл '{target}' не знайдено.")

        ext = os.path.splitext(target)[1].lower()
        if ext == ".csv":
            df = pd.read_csv(target)
        elif ext == ".json":
            with open(target, "r", encoding="utf-8") as f:
                raw = json.load(f)
            df = pd.DataFrame(raw)
        else:
            raise ValueError(f"Непідтримуваний формат файлу: '{ext}'. Використовуйте .csv або .json.")

        self._filepath = target
        return self._clean_and_validate(df)

    def _clean_and_validate(self, df: pd.DataFrame) -> pd.DataFrame:
        """Перевіряє наявність стовпців x і y, видаляє пропуски та сортує дані за x."""
        if "x" not in df.columns or "y" not in df.columns:
            raise KeyError("Файл повинен містити числові стовпці 'x' та 'y'.")

        df = df[["x", "y"]].copy()
        df["x"] = pd.to_numeric(df["x"], errors="coerce")
        df["y"] = pd.to_numeric(df["y"], errors="coerce")
        df = df.dropna().drop_duplicates(subset=["x"]).sort_values(by="x").reset_index(drop=True)

        if len(df) < 5:
            raise ValueError("Недостатньо коректних точок для чисельного аналізу (потрібно щонайменше 5).")

        self._df = df
        self._x = df["x"].to_numpy(dtype=float)
        self._y = df["y"].to_numpy(dtype=float)
        return self._df
