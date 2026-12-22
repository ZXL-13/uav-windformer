"""数据准备、模型加载与推理的统一入口（训练 / 评估 / 页面共用）。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import data as data_mod
from .model import WindFormer, WindFormerConfig

DEFAULT_INPUT_STEPS = 12
DEFAULT_FUTURE_STEPS = 6


@dataclass
class PreparedData:
    df: Any
    features: np.ndarray
    X: np.ndarray
    Y: np.ndarray
    meta: Any
    split: data_mod.DataSplit
    input_steps: int = DEFAULT_INPUT_STEPS
    future_steps: int = DEFAULT_FUTURE_STEPS


def prepare_data(
    csv_path: str | Path,
    input_steps: int = DEFAULT_INPUT_STEPS,
    future_steps: int = DEFAULT_FUTURE_STEPS,
    split_mode: str = "session",
) -> PreparedData:
    df = data_mod.load_wind_csv(str(csv_path))
    features = data_mod.build_features(df)
    X, Y, meta = data_mod.build_windows(
        features,
        df["session"].to_numpy(),
        input_steps=input_steps,
        future_steps=future_steps,
    )
    if split_mode == "session":
        split = data_mod.session_stratified_split(meta)
    elif split_mode == "chrono":
        split = data_mod.chronological_split(len(X))
    else:
        raise ValueError(f"未知 split_mode: {split_mode}")
    return PreparedData(
        df=df,
        features=features,
        X=X,
        Y=Y,
        meta=meta,
        split=split,
        input_steps=input_steps,
        future_steps=future_steps,
    )


class WindPredictor:
    """加载 checkpoint 并输出物理单位的风矢量预测。"""

    def __init__(
        self,
        model: WindFormer,
        scaler: data_mod.FeatureScaler,
        input_steps: int,
        future_steps: int,
        meta: dict | None = None,
    ):
        self.model = model.eval()
        self.scaler = scaler
        self.input_steps = input_steps
        self.future_steps = future_steps
        self.meta = meta or {}

    @classmethod
    def load(cls, ckpt_path: str | Path, device: str = "cpu") -> "WindPredictor":
        ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        config = WindFormerConfig.from_dict(ckpt["model_config"])
        model = WindFormer(config).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        scaler = data_mod.FeatureScaler.from_dict(ckpt["scaler"])
        return cls(
            model=model,
            scaler=scaler,
            input_steps=int(ckpt.get("input_steps", DEFAULT_INPUT_STEPS)),
            future_steps=int(ckpt.get("future_steps", DEFAULT_FUTURE_STEPS)),
            meta={
                "best_epoch": ckpt.get("best_epoch"),
                "best_val_loss": ckpt.get("best_val_loss"),
                "cfg": config.to_dict(),
                "metrics": ckpt.get("metrics", {}),
                "trained_at": ckpt.get("trained_at", ""),
                "params": model.count_parameters(),
            },
        )

    @torch.no_grad()
    def predict_features(self, history_features: np.ndarray) -> np.ndarray:
        """输入历史特征 [T, 6]（物理单位）-> 未来 [K, 2] (u, v)（m/s）。"""
        history = np.asarray(history_features, dtype=np.float32)
        if history.shape != (self.input_steps, 6):
            raise ValueError(
                f"history 形状应为 ({self.input_steps}, 6)，当前 {history.shape}"
            )
        x_norm = (history - self.scaler.mean) / self.scaler.std
        x_tensor = torch.from_numpy(x_norm[None, :, None, :].astype(np.float32))
        out = self.model(x_tensor).cpu().numpy()  # [1, K, 1, 3]
        return self.scaler.inverse_y(out)[0, :, 0, :2]

    @torch.no_grad()
    def predict_windows(self, X_raw: np.ndarray) -> np.ndarray:
        """批量预测原始窗口 X [N, T, 1, 6] -> 物理单位 [N, K, 2]。"""
        X_raw = np.asarray(X_raw, dtype=np.float32)
        X_norm = self.scaler.transform_x(X_raw)
        preds = []
        batch = 128
        for i in range(0, len(X_norm), batch):
            xb = torch.from_numpy(X_norm[i : i + batch])
            out = self.model(xb).cpu().numpy()  # [b, K, 1, 3]
            out_phys = self.scaler.inverse_y(out)
            preds.append(out_phys[:, :, 0, :2])
        return np.concatenate(preds, axis=0)

    def predict_history(self, speeds, directions, rel_x=0.0, rel_y=0.0) -> np.ndarray:
        """给定 T 步历史风速/风向（度）-> 未来 K 步 [u, v]。"""
        history = history_to_features(speeds, directions, rel_x=rel_x, rel_y=rel_y)
        return self.predict_features(history)


def history_to_features(
    speeds, directions, rel_x: float = 0.0, rel_y: float = 0.0
) -> np.ndarray:
    """把历史风速/风向序列转成模型输入特征 [T, 6]。"""
    speeds = np.asarray(speeds, dtype=np.float64)
    directions = np.asarray(directions, dtype=np.float64)
    if speeds.shape != directions.shape or speeds.ndim != 1:
        raise ValueError("speeds 与 directions 需为等长一维序列")
    u, v = data_mod.wind_to_uv(speeds, directions)
    x = np.full_like(u, float(rel_x))
    y = np.full_like(u, float(rel_y))
    z = np.full_like(u, data_mod.DEFAULT_SENSOR_HEIGHT_M)
    w = np.zeros_like(u)
    return np.stack([x, y, z, u, v, w], axis=-1).astype(np.float32)
