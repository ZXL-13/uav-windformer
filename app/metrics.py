"""风场预测评估指标与持续性基线。

所有指标均在物理单位（m/s、度）下计算：
- 风速误差：pred_speed = ||[u, v]|| 与 true_speed 对比
- 风向误差：环形角度差，默认只统计真实风速 >= 0.5 m/s 的样本（静风时风向不稳定）
- 持续性基线（persistence）：直接把历史最后一步的风矢量复制到未来 K 步
"""

from __future__ import annotations

import numpy as np

from .data import uv_to_speed_dir

MIN_SPEED_FOR_DIRECTION = 0.5


def _as_uv_pair(pred_uv, true_uv, future_steps: int = None):
    pred = np.asarray(pred_uv, dtype=np.float64)
    true = np.asarray(true_uv, dtype=np.float64)
    if pred.shape != true.shape or pred.shape[-1] != 2:
        raise ValueError(f"pred/true 形状需一致且最后一维为 2，当前 {pred.shape} / {true.shape}")
    if future_steps is not None:
        pred = pred.reshape(-1, future_steps, 2)
        true = true.reshape(-1, future_steps, 2)
    return pred, true


def circular_abs_diff(pred_dir_deg, true_dir_deg):
    """环形角度绝对差（0~180°）。"""
    diff = (
        np.asarray(pred_dir_deg, dtype=np.float64)
        - np.asarray(true_dir_deg, dtype=np.float64)
        + 180.0
    ) % 360.0 - 180.0
    return np.abs(diff)


def speed_metrics(
    pred_uv,
    true_uv,
    future_steps: int | None = None,
    min_speed_for_dir: float = MIN_SPEED_FOR_DIRECTION,
) -> dict:
    """计算风速 RMSE / MAE / 偏差 / R² 与风向平均、中位绝对误差。"""
    pred, true = _as_uv_pair(pred_uv, true_uv, future_steps)
    pred_speed, pred_dir = uv_to_speed_dir(pred[..., 0], pred[..., 1])
    true_speed, true_dir = uv_to_speed_dir(true[..., 0], true[..., 1])

    err = pred_speed - true_speed
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    sst = float(np.sum((true_speed - true_speed.mean()) ** 2))
    r2 = 1.0 - float(np.sum(err**2)) / sst if sst > 0 else 0.0

    mask = (true_speed >= min_speed_for_dir) & (pred_speed > 1e-6)
    if mask.any():
        angle = circular_abs_diff(pred_dir[mask], true_dir[mask])
        dir_mae = float(angle.mean())
        dir_median = float(np.median(angle))
    else:
        dir_mae = dir_median = float("nan")

    return {
        "n": int(true_speed.size),
        "n_dir": int(mask.sum()),
        "speed_rmse": rmse,
        "speed_mae": mae,
        "speed_bias": bias,
        "speed_r2": r2,
        "dir_mae": dir_mae,
        "dir_median": dir_median,
        "pred_speed_mean": float(pred_speed.mean()),
        "true_speed_mean": float(true_speed.mean()),
    }


def per_horizon_metrics(pred_uv, true_uv, min_speed_for_dir: float = MIN_SPEED_FOR_DIRECTION):
    """按预测步长 1..K 分别计算指标。

    返回 list[dict]，每个 dict 含 step / speed_rmse / speed_mae / dir_mae / n。
    """
    pred, true = _as_uv_pair(pred_uv, true_uv)
    if pred.ndim == 2:  # [K, 2] -> [1, K, 2]
        pred, true = pred[None, ...], true[None, ...]
    out = []
    for k in range(pred.shape[1]):
        m = speed_metrics(pred[:, k, :], true[:, k, :], min_speed_for_dir=min_speed_for_dir)
        out.append(
            {
                "step": k + 1,
                "speed_rmse": m["speed_rmse"],
                "speed_mae": m["speed_mae"],
                "dir_mae": m["dir_mae"],
                "n": m["n"],
            }
        )
    return out


def persistence_predict(X: np.ndarray, future_steps: int) -> np.ndarray:
    """持续性基线：未来每一步都等于输入历史最后一步的 (u, v)。

    X: [N, T, 1, 6] -> [N, K, 2]
    """
    X = np.asarray(X)
    if X.ndim != 4 or X.shape[-1] < 5:
        raise ValueError(f"X 形状应为 [N, T, S, 6]，当前 {X.shape}")
    last_uv = X[:, -1, 0, 3:5]
    return np.repeat(last_uv[:, None, :], future_steps, axis=1)


def persistence_from_last(last_uv: np.ndarray, future_steps: int) -> np.ndarray:
    """给定最后一步 (u,v) [..., 2]，复制到未来 future_steps 步。"""
    last = np.asarray(last_uv, dtype=np.float32)
    return np.repeat(last[..., None, :], future_steps, axis=-2)


def vector_to_wind_speed_dir(uv: np.ndarray):
    """便于可视化：uv [..., 2] -> (speed, direction_deg)。"""
    return uv_to_speed_dir(uv[..., 0], uv[..., 1])
