import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def test_tiny_train_run_produces_outputs(tmp_path):
    out_dir = tmp_path / "run"
    cmd = [
        sys.executable,
        "-m",
        "app.train",
        "--out",
        str(out_dir),
        "--epochs",
        "2",
        "--warmup",
        "1",
        "--patience",
        "1",
        "--batch-size",
        "64",
        "--d-model",
        "16",
        "--nhead",
        "2",
        "--layers",
        "1",
        "--dim-ff",
        "32",
        "--threads",
        "2",
    ]
    proc = subprocess.run(
        cmd, cwd=str(ROOT), capture_output=True, text=True, timeout=300
    )
    assert proc.returncode == 0, proc.stderr[-2000:]

    for name in [
        "windformer.pt",
        "training_history.csv",
        "metrics.json",
        "predictions.csv",
        "run_config.json",
    ]:
        assert (out_dir / name).exists(), name

    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["split"]["mode"] == "session"
    assert metrics["split"]["test"] == 69
    assert {"speed_rmse", "speed_mae", "dir_mae"} <= set(metrics["model_test"])
    assert {"speed_rmse", "speed_mae", "dir_mae"} <= set(metrics["persistence_test"])
    assert len(metrics["per_horizon"]["model"]) == 6

    preds = pd.read_csv(out_dir / "predictions.csv")
    assert len(preds) == 69 * 6
    assert preds["future_step"].min() == 1
    assert preds["future_step"].max() == 6
    assert preds["pred_speed"].notna().all()
    assert preds["pers_dir"].notna().all()


def test_app_renders_without_exception():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120)
    at.run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    tab_labels = [t.label for t in at.tabs]
    assert tab_labels == ["预测回放", "模型评估", "数据与口径", "模型与复现"]
    labels = [mm.label for mm in at.metric]
    assert "WindFormer 测试 RMSE" in labels
    assert "持续性基线 RMSE" in labels
