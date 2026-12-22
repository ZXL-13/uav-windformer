import numpy as np
import pytest

from app import metrics as mm


def test_circular_diff_wraps():
    assert mm.circular_abs_diff(350, 10) == pytest.approx(20)
    assert mm.circular_abs_diff(10, 350) == pytest.approx(20)
    assert mm.circular_abs_diff(359, 1) == pytest.approx(2)
    assert mm.circular_abs_diff(180, 0) == pytest.approx(180)
    assert mm.circular_abs_diff(0, 0) == pytest.approx(0)


def test_perfect_prediction_metrics():
    uv = np.array([[[3.0, 4.0], [0.0, 2.0]]])  # [1,2,2]
    m = mm.speed_metrics(uv, uv)
    assert m["speed_rmse"] == pytest.approx(0.0, abs=1e-9)
    assert m["speed_mae"] == pytest.approx(0.0, abs=1e-9)
    assert m["speed_bias"] == pytest.approx(0.0, abs=1e-9)
    assert m["dir_mae"] == pytest.approx(0.0, abs=1e-6)


def test_speed_metrics_known_error():
    # 真实均为 2 m/s，预测均为 3 m/s -> bias=1, MAE=1, RMSE=1
    true = np.zeros((1, 3, 2))
    true[..., 0] = -2.0  # 风从东来 -> u=-2, speed=2
    pred = np.zeros((1, 3, 2))
    pred[..., 0] = -3.0
    m = mm.speed_metrics(pred, true)
    assert m["speed_rmse"] == pytest.approx(1.0)
    assert m["speed_mae"] == pytest.approx(1.0)
    assert m["speed_bias"] == pytest.approx(1.0)


def test_low_speed_masked_for_direction():
    true = np.array([[[-5.0, 0.0], [-0.2, 0.0]]])  # 5 m/s 和 0.2 m/s
    pred = np.array([[[-5.0, 0.0], [-0.2, 0.0]]])
    m = mm.speed_metrics(pred, true)
    assert m["n"] == 2
    assert m["n_dir"] == 1  # 0.2 m/s 不计入风向误差

    # 极端静风时不应出现 NaN
    calm = np.array([[[-0.1, 0.0]]])
    m2 = mm.speed_metrics(calm, calm)
    assert m2["n_dir"] == 0
    assert np.isnan(m2["dir_mae"])


def test_persistence_predict():
    X = np.arange(1 * 2 * 1 * 6, dtype=np.float32).reshape(1, 2, 1, 6)
    P = mm.persistence_predict(X, 4)
    assert P.shape == (1, 4, 2)
    last_uv = X[0, -1, 0, 3:5]
    for k in range(4):
        assert np.allclose(P[0, k], last_uv)


def test_per_horizon_metrics():
    true = np.zeros((2, 3, 2))
    true[..., 0] = -2.0
    pred = np.stack(
        [true[:, 0] + np.array([0.0, 0.0]), true[:, 1] + np.array([-1.0, 0.0]), true[:, 2] + np.array([-2.0, 0.0])],
        axis=1,
    )
    out = mm.per_horizon_metrics(pred, true)
    assert [r["step"] for r in out] == [1, 2, 3]
    assert out[0]["speed_rmse"] == pytest.approx(0.0)
    assert out[1]["speed_rmse"] == pytest.approx(1.0)
    assert out[2]["speed_rmse"] == pytest.approx(2.0)
    assert all(r["n"] == 2 for r in out)


def test_metric_input_validation():
    with pytest.raises(ValueError):
        mm.speed_metrics(np.zeros((2, 2)), np.zeros((2, 3)))
    with pytest.raises(ValueError):
        mm.persistence_predict(np.zeros((2, 2)), 3)
