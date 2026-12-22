"""WindFormer 训练、验证与测试脚本。

用法（在项目根目录）:
    python -m app.train
    python -m app.train --epochs 120 --d-model 64 --layers 2 --patience 25

产物（默认 outputs/）:
    windformer.pt            最佳 checkpoint（含模型配置、标准化参数、指标）
    training_history.csv     每个 epoch 的 loss / 验证集指标 / 学习率
    metrics.json             测试集指标（模型 vs 持续性基线、分步误差）
    predictions.csv          测试集逐窗口逐未来步的预测与误差明细
    run_config.json          本次训练的超参数
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from . import data as data_mod
from . import metrics as metrics_mod
from .inference import DEFAULT_FUTURE_STEPS, DEFAULT_INPUT_STEPS, prepare_data
from .model import WindFormer, WindFormerConfig, WindPredictionLoss


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="WindFormer 单点风场短时预测训练")
    p.add_argument("--data", default="data/wind_sample.csv")
    p.add_argument("--out", default="outputs")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dim-ff", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--alpha", type=float, default=0.2, help="风向损失权重")
    p.add_argument("--beta", type=float, default=0.2, help="风速幅值损失权重")
    p.add_argument("--no-residual", action="store_true", help="关闭残差预测（直接回归绝对值）")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument(
        "--split",
        choices=("session", "chrono"),
        default="session",
        help="数据切分：session=按会话分层各段时间切分；chrono=全局按时间切分",
    )
    p.add_argument(
        "--select-metric",
        choices=("val_rmse", "val_loss"),
        default="val_rmse",
        help="早停与保存最佳模型的验证指标：物理单位风速 RMSE 或复合 loss",
    )
    return p.parse_args()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(
    model: WindFormer,
    loader: DataLoader,
    criterion: WindPredictionLoss,
    scaler: data_mod.FeatureScaler,
    true_uv: np.ndarray,
) -> tuple[float, dict]:
    """返回加权平均 loss 与物理单位风速/风向指标。"""
    model.eval()
    total_loss, total_n = 0.0, 0
    preds = []
    for xb, yb in loader:
        out = model(xb)
        loss = criterion(out, yb)["loss"].item()
        total_loss += loss * len(xb)
        total_n += len(xb)
        pred_phys = scaler.inverse_y(out.cpu().numpy())  # [b, K, 1, 3]
        preds.append(pred_phys[:, :, 0, :2])
    pred_uv = np.concatenate(preds, axis=0)
    return total_loss / max(total_n, 1), metrics_mod.speed_metrics(pred_uv, true_uv)


def make_predictions_df(
    data,
    scaler: data_mod.FeatureScaler,
    model: WindFormer,
    test_idx: np.ndarray,
    input_steps: int,
    future_steps: int,
) -> tuple[pd.DataFrame, dict, dict]:
    model.eval()
    X_test = data.X[test_idx]
    Y_test = data.Y[test_idx]
    X_norm = torch.from_numpy(scaler.transform_x(X_test))

    with torch.no_grad():
        out_norm = model(X_norm).cpu().numpy()
        pred_uv = scaler.inverse_y(out_norm)[:, :, 0, :2]
    pred_uv = np.asarray(pred_uv, dtype=np.float64)

    true_uv = Y_test[:, :, 0, :2].astype(np.float64)
    pers_uv = metrics_mod.persistence_predict(X_test, future_steps).astype(np.float64)

    model_metrics = metrics_mod.speed_metrics(pred_uv, true_uv)
    pers_metrics = metrics_mod.speed_metrics(pers_uv, true_uv)

    meta = data.meta.iloc[test_idx].reset_index(drop=True)
    true_speed, true_dir = metrics_mod.vector_to_wind_speed_dir(true_uv)
    pred_speed, pred_dir = metrics_mod.vector_to_wind_speed_dir(pred_uv)
    pers_speed, pers_dir = metrics_mod.vector_to_wind_speed_dir(pers_uv)

    rows = []
    for i in range(len(test_idx)):
        for k in range(future_steps):
            t_idx = int(meta.loc[i, "row_start"]) + input_steps + k
            true_s = float(true_speed[i, k])
            dir_ok = true_s >= metrics_mod.MIN_SPEED_FOR_DIRECTION
            rows.append(
                {
                    "window_id": int(test_idx[i]),
                    "session": int(meta.loc[i, "session"]),
                    "future_step": k + 1,
                    "future_time": str(data.df["time"].iloc[t_idx]),
                    "true_u": float(true_uv[i, k, 0]),
                    "true_v": float(true_uv[i, k, 1]),
                    "true_speed": true_s,
                    "true_dir": float(true_dir[i, k]),
                    "pred_u": float(pred_uv[i, k, 0]),
                    "pred_v": float(pred_uv[i, k, 1]),
                    "pred_speed": float(pred_speed[i, k]),
                    "pred_dir": float(pred_dir[i, k]),
                    "pers_u": float(pers_uv[i, k, 0]),
                    "pers_v": float(pers_uv[i, k, 1]),
                    "pers_speed": float(pers_speed[i, k]),
                    "pers_dir": float(pers_dir[i, k]),
                    "pred_speed_err": float(pred_speed[i, k] - true_s),
                    "pers_speed_err": float(pers_speed[i, k] - true_s),
                    "pred_dir_err": (
                        float(metrics_mod.circular_abs_diff(pred_dir[i, k], true_dir[i, k]))
                        if dir_ok
                        else np.nan
                    ),
                    "pers_dir_err": (
                        float(metrics_mod.circular_abs_diff(pers_dir[i, k], true_dir[i, k]))
                        if dir_ok
                        else np.nan
                    ),
                }
            )
    return pd.DataFrame(rows), model_metrics, pers_metrics


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.threads)
    set_seed(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = prepare_data(
        args.data,
        input_steps=DEFAULT_INPUT_STEPS,
        future_steps=DEFAULT_FUTURE_STEPS,
        split_mode=args.split,
    )
    split = data.split
    scaler = data_mod.FeatureScaler.fit(data.X[split.train])
    X_norm = scaler.transform_x(data.X)
    Y_norm = scaler.transform_y(data.Y)

    def make_loader(idx, shuffle: bool):
        ds = TensorDataset(
            torch.from_numpy(X_norm[idx]), torch.from_numpy(Y_norm[idx])
        )
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle)

    train_loader = make_loader(split.train, shuffle=True)
    val_loader = make_loader(split.val, shuffle=False)
    test_loader = make_loader(split.test, shuffle=False)

    model_config = WindFormerConfig(
        input_time_steps=DEFAULT_INPUT_STEPS,
        future_steps=DEFAULT_FUTURE_STEPS,
        d_model=args.d_model,
        nhead=args.nhead,
        num_encoder_layers=args.layers,
        dim_feedforward=args.dim_ff,
        dropout=args.dropout,
        residual=not args.no_residual,
    )
    model = WindFormer(model_config)
    criterion = WindPredictionLoss(alpha=args.alpha, beta=args.beta)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, args.epochs - args.warmup),
        eta_min=1e-6,
    )

    val_true_uv = data.Y[split.val][:, :, 0, :2].astype(np.float64)
    best_score = float("inf")
    best_epoch = 0
    best_val_loss = float("nan")
    best_val_rmse = float("nan")
    bad_epochs = 0
    history = []
    ckpt_path = out_dir / "windformer.pt"

    print(
        f"数据: {len(data.df)} 行, {int(data.df['session'].nunique())} 段; "
        f"窗口 {len(data.X)} (train/val/test = "
        f"{len(split.train)}/{len(split.val)}/{len(split.test)})"
    )
    print(
        f"模型: d_model={args.d_model}, layers={args.layers}, "
        f"params={model.count_parameters():,}, residual={not args.no_residual}"
    )

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        # 线性 warmup（前 warmup 个 epoch），之后由 CosineAnnealingLR 接管
        if epoch <= args.warmup:
            lr = args.lr * epoch / args.warmup
            for group in optimizer.param_groups:
                group["lr"] = lr

        model.train()
        train_loss = 0.0
        seen = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            train_loss += loss.item() * len(xb)
            seen += len(xb)
        train_loss /= max(seen, 1)

        val_loss, val_metrics = evaluate(
            model, val_loader, criterion, scaler, val_true_uv
        )
        if epoch >= args.warmup:
            scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_speed_rmse": val_metrics["speed_rmse"],
                "val_speed_mae": val_metrics["speed_mae"],
                "val_dir_mae": val_metrics["dir_mae"],
                "lr": current_lr,
            }
        )

        score = val_loss if args.select_metric == "val_loss" else val_metrics["speed_rmse"]
        if score < best_score - 1e-6:
            best_score = score
            best_epoch = epoch
            best_val_loss = val_loss
            best_val_rmse = val_metrics["speed_rmse"]
            bad_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model_config.to_dict(),
                    "scaler": scaler.to_dict(),
                    "input_steps": DEFAULT_INPUT_STEPS,
                    "future_steps": DEFAULT_FUTURE_STEPS,
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                    "best_val_rmse": best_val_rmse,
                    "selection_metric": args.select_metric,
                    "data_file": str(args.data),
                    "trained_at": datetime.now().isoformat(timespec="seconds"),
                },
                ckpt_path,
            )
        else:
            bad_epochs += 1

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:3d}/{args.epochs} | train {train_loss:.4f} | "
                f"val {val_loss:.4f} | val RMSE {val_metrics['speed_rmse']:.3f} | "
                f"lr {current_lr:.2e}"
            )
        if bad_epochs >= args.patience:
            print(f"早停于 epoch {epoch}（最佳 epoch {best_epoch}）")
            break

    train_seconds = time.time() - t0
    history_df = pd.DataFrame(history)
    history_df.to_csv(out_dir / "training_history.csv", index=False)

    # 用最佳权重做测试集评估
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    test_loss, test_speed_metrics = evaluate(
        model,
        test_loader,
        criterion,
        scaler,
        data.Y[split.test][:, :, 0, :2].astype(np.float64),
    )
    pred_df, model_metrics, pers_metrics = make_predictions_df(
        data,
        scaler,
        model,
        split.test,
        DEFAULT_INPUT_STEPS,
        DEFAULT_FUTURE_STEPS,
    )
    pred_df.to_csv(out_dir / "predictions.csv", index=False)

    per_horizon = {
        "model": metrics_mod.per_horizon_metrics(
            pred_df[["pred_u", "pred_v"]].to_numpy().reshape(-1, DEFAULT_FUTURE_STEPS, 2),
            pred_df[["true_u", "true_v"]].to_numpy().reshape(-1, DEFAULT_FUTURE_STEPS, 2),
        ),
        "persistence": metrics_mod.per_horizon_metrics(
            pred_df[["pers_u", "pers_v"]].to_numpy().reshape(-1, DEFAULT_FUTURE_STEPS, 2),
            pred_df[["true_u", "true_v"]].to_numpy().reshape(-1, DEFAULT_FUTURE_STEPS, 2),
        ),
    }

    test_meta = data.meta.iloc[split.test]
    summary = {
        "data": {
            "file": str(args.data),
            "rows": int(len(data.df)),
            "sessions": int(data.df["session"].nunique()),
            "windows": int(len(data.X)),
            "input_steps": DEFAULT_INPUT_STEPS,
            "future_steps": DEFAULT_FUTURE_STEPS,
            "history_seconds": DEFAULT_INPUT_STEPS * 2,
            "horizon_seconds": DEFAULT_FUTURE_STEPS * 2,
        },
        "split": {
            "mode": args.split,
            "train": int(len(split.train)),
            "val": int(len(split.val)),
            "test": int(len(split.test)),
            "test_session": sorted(int(x) for x in test_meta["session"].unique()),
            "test_time_range": [
                str(data.df["time"].iloc[int(test_meta["row_start"].min())]),
                str(data.df["time"].iloc[int(test_meta["future_end"].max())]),
            ],
        },
        "model": {
            "config": model_config.to_dict(),
            "params": int(model.count_parameters()),
            "best_epoch": int(best_epoch),
            "epochs_run": int(len(history_df)),
            "selection_metric": args.select_metric,
            "best_val_loss": float(best_val_loss),
            "best_val_rmse": float(best_val_rmse),
            "train_seconds": round(train_seconds, 2),
            "seed": args.seed,
        },
        "model_test": {
            **model_metrics,
            "loss": test_loss,
        },
        "persistence_test": pers_metrics,
        "per_horizon": per_horizon,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "run_config.json").write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8"
    )

    ckpt["test_metrics"] = summary["model_test"]
    ckpt["baseline_metrics"] = summary["persistence_test"]
    torch.save(ckpt, ckpt_path)

    print("\n" + "=" * 62)
    print(f"最佳 epoch: {best_epoch} / 实际训练 {len(history_df)} epochs / {train_seconds:.1f}s")
    print(
        f"测试集（{len(split.test)} 个窗口，来自会话 "
        f"{sorted(int(x) for x in test_meta['session'].unique())}）："
    )
    for name, m in [("WindFormer", model_metrics), ("Persistence", pers_metrics)]:
        print(
            f"  {name:<11} RMSE {m['speed_rmse']:.3f} m/s | MAE {m['speed_mae']:.3f} | "
            f"Bias {m['speed_bias']:+.3f} | R2 {m['speed_r2']:.3f} | "
            f"DirMAE {m['dir_mae']:.1f}° (median {m['dir_median']:.1f}°)"
        )
    print(f"产物已写入: {out_dir.resolve()}")
    print("=" * 62)


if __name__ == "__main__":
    main()
