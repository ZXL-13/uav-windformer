"""风场数据读取、清洗、特征工程与滑动窗口。

数据单位与约定：
- 风速：m/s；风向：度（气象约定：风的来向，0°=北，90°=东）
- 水平风矢量：u = -speed * sin(dir)，v = -speed * cos(dir)（东向/北向为正）
- 模型输入 6 维特征：[x, y, z, u, v, w]（相对位置 m / 高度 m / 风速分量 m/s）
- 模型输出：未来 K 步的 [u, v, w]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

FEATURE_NAMES = ("x", "y", "z", "u", "v", "w")
TARGET_INDICES = (3, 4, 5)  # 对应 [u, v, w]
W_INDEX = 5
REQUIRED_COLUMNS = (
    "time",
    "session",
    "wind_speed_true",
    "wind_dir_true",
    "wind_speed_meas",
    "wind_dir_meas",
    "temperature",
    "humidity",
    "pressure",
    "rel_x_m",
    "rel_y_m",
)
DEFAULT_SENSOR_HEIGHT_M = 100.0


def load_wind_csv(path: str) -> pd.DataFrame:
    """读取清洗后的风场 CSV，并做基础类型校验。"""
    df = pd.read_csv(path, encoding="utf-8")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"数据缺少列: {missing}")
    numeric = [c for c in REQUIRED_COLUMNS if c not in ("time",)]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[numeric].isna().any().any():
        # 单点气象站数据允许按会话前后向填补少量缺失
        df[numeric] = df.groupby("session")[numeric].transform(
            lambda s: s.ffill().bfill()
        )
    if df[numeric].isna().any().any():
        raise ValueError("数据仍存在无法填补的缺失值")
    df["time"] = df["time"].astype(str)
    return df.reset_index(drop=True)


def wind_to_uv(speed: Iterable[float], direction_deg: Iterable[float]):
    """风速 + 风向（来向）-> (u, v)。"""
    speed = np.asarray(speed, dtype=np.float64)
    rad = np.deg2rad(np.asarray(direction_deg, dtype=np.float64))
    return -speed * np.sin(rad), -speed * np.cos(rad)


def uv_to_speed_dir(u: np.ndarray, v: np.ndarray):
    """(u, v) -> 风速 + 风向（0~360°）。"""
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    speed = np.hypot(u, v)
    direction = np.rad2deg(np.arctan2(-u, -v)) % 360.0
    return speed, direction


def build_features(
    df: pd.DataFrame, sensor_height_m: float = DEFAULT_SENSOR_HEIGHT_M
) -> np.ndarray:
    """把数据表转换为模型输入特征 [N, 6]：[x, y, z, u, v, w]。

    位置使用相对坐标（米），不保留绝对经纬度；z 为固定传感器高度（数据中未测高度，
    取 100 m 作为占位），w 无垂直测风数据置 0。由于单点场景下 z / w 为常数，
    标准化后为 0，实际有效信息集中在 u / v。
    """
    u, v = wind_to_uv(df["wind_speed_true"].to_numpy(), df["wind_dir_true"].to_numpy())
    x = df["rel_x_m"].to_numpy(dtype=np.float64)
    y = df["rel_y_m"].to_numpy(dtype=np.float64)
    z = np.full_like(x, sensor_height_m, dtype=np.float64)
    w = np.zeros_like(x)
    return np.stack([x, y, z, u, v, w], axis=-1).astype(np.float32)


def build_windows(
    features: np.ndarray,
    sessions: np.ndarray,
    input_steps: int = 12,
    future_steps: int = 6,
):
    """按会话分别构造滑动窗口，禁止窗口跨会话（10 分钟断档）。

    返回:
        X: [N, T, 1, 6]
        Y: [N, K, 1, 3]  （只含 u, v, w）
        meta: 每个窗口的会话与行号信息
    """
    if len(features) != len(sessions):
        raise ValueError("features 与 sessions 长度不一致")
    xs, ys, meta = [], [], []
    for session in sorted(pd.unique(sessions)):
        rows = np.flatnonzero(sessions == session)
        seg = features[rows]
        n_win = len(seg) - input_steps - future_steps + 1
        for start in range(max(n_win, 0)):
            xs.append(seg[start : start + input_steps])
            ys.append(
                seg[
                    start + input_steps : start + input_steps + future_steps,
                    TARGET_INDICES,
                ]
            )
            meta.append(
                {
                    "session": int(session),
                    "row_start": int(rows[start]),
                    "history_end": int(rows[start + input_steps - 1]),
                    "future_end": int(
                        rows[start + input_steps + future_steps - 1]
                    ),
                }
            )
    if not xs:
        raise ValueError("数据长度不足，无法构造任何窗口")
    X = np.stack(xs)[:, :, None, :].astype(np.float32)
    Y = np.stack(ys)[:, :, None, :].astype(np.float32)
    return X, Y, pd.DataFrame(meta)


@dataclass(frozen=True)
class DataSplit:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def chronological_split(n: int, train_ratio=0.7, val_ratio=0.15) -> DataSplit:
    """按窗口顺序切分（时间在后的是测试集），不打乱。"""
    train_n = int(n * train_ratio)
    val_n = int(n * val_ratio)
    if train_n <= 0 or val_n <= 0 or train_n + val_n >= n:
        raise ValueError(f"样本数 {n} 不足以切分 train/val/test")
    return DataSplit(
        train=np.arange(0, train_n),
        val=np.arange(train_n, train_n + val_n),
        test=np.arange(train_n + val_n, n),
    )


def session_stratified_split(
    meta: pd.DataFrame, train_ratio=0.7, val_ratio=0.15
) -> DataSplit:
    """按采集会话分层、会话内部按时间顺序 70/15/15 切分。

    这样两段采集（12:25-12:30 与 12:40-12:41）都同时出现在训练/验证/测试中，
    避免“测试集全部来自风速偏高的后一时段”带来的分布漂移；同时每个会话内
    仍然保证训练在前、测试在后，窗口不跨会话。
    """
    train_idx, val_idx, test_idx = [], [], []
    for _, rows in meta.groupby("session", sort=True):
        idx = rows.index.to_numpy()
        n = len(idx)
        train_n = int(n * train_ratio)
        val_n = int(n * val_ratio)
        if train_n <= 0 or val_n <= 0 or train_n + val_n >= n:
            raise ValueError(f"会话窗口数 {n} 不足以切分")
        train_idx.extend(idx[:train_n])
        val_idx.extend(idx[train_n : train_n + val_n])
        test_idx.extend(idx[train_n + val_n :])
    return DataSplit(
        train=np.sort(np.asarray(train_idx)),
        val=np.sort(np.asarray(val_idx)),
        test=np.sort(np.asarray(test_idx)),
    )


@dataclass
class FeatureScaler:
    """按训练集统计量做 Z-Score 标准化（防止验证/测试集信息泄漏）。"""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, X_train: np.ndarray) -> "FeatureScaler":
        flat = X_train.reshape(-1, X_train.shape[-1]).astype(np.float64)
        mean = flat.mean(axis=0)
        std = flat.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)  # 常数特征（z、w）保持为 0
        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32))

    def transform_x(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean) / self.std).astype(np.float32)

    def transform_y(self, Y: np.ndarray) -> np.ndarray:
        mean = self.mean[list(TARGET_INDICES)]
        std = self.std[list(TARGET_INDICES)]
        return ((Y - mean) / std).astype(np.float32)

    def inverse_y(self, Y: np.ndarray) -> np.ndarray:
        mean = self.mean[list(TARGET_INDICES)]
        std = self.std[list(TARGET_INDICES)]
        return (Y * std + mean).astype(np.float32)

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "FeatureScaler":
        return cls(
            mean=np.asarray(d["mean"], dtype=np.float32),
            std=np.asarray(d["std"], dtype=np.float32),
        )
