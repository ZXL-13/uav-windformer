# -*- coding: utf-8 -*-
"""Streamlit 演示界面：预测回放 / 模型评估 / 数据与口径 / 模型与复现。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app import metrics as metrics_mod  # noqa: E402
from app.data import uv_to_speed_dir  # noqa: E402
from app.inference import WindPredictor, prepare_data  # noqa: E402

st.set_page_config(page_title="WindFormer · 无人机低空风场短时预测 Demo", page_icon="🌬️", layout="wide")

DATA_PATH = ROOT / "data" / "wind_sample.csv"
OUT_DIR = ROOT / "outputs"
CKPT_PATH = OUT_DIR / "windformer.pt"
REPO_URL = "https://github.com/ZXL-13/uav-windformer"


@st.cache_data(show_spinner=False)
def load_bundle(data_path: str, out_dir: str):
    out = Path(out_dir)
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    data = prepare_data(data_path, split_mode=metrics["split"]["mode"])
    preds = pd.read_csv(out / "predictions.csv")
    history = pd.read_csv(out / "training_history.csv")
    return data, metrics, preds, history


@st.cache_resource(show_spinner=False)
def load_predictor(ckpt_path: str) -> WindPredictor:
    return WindPredictor.load(ckpt_path)


data, m, preds, history = load_bundle(str(DATA_PATH), str(OUT_DIR))
predictor = load_predictor(str(CKPT_PATH))
df = data.df
T = data.input_steps
K = data.future_steps
mt = m["model_test"]
pt = m["persistence_test"]
best_epoch = int(m["model"]["best_epoch"])
test_windows = sorted(int(x) for x in preds["window_id"].unique())


def window_info(wid: int) -> dict:
    row = data.meta.iloc[wid]
    start = int(row["row_start"])
    h_end = start + T - 1
    f_start = h_end + 1
    f_end = f_start + K - 1
    return {
        "window_id": wid,
        "session": int(row["session"]),
        "start": start,
        "h_end": h_end,
        "f_start": f_start,
        "f_end": f_end,
        "history_times": df["time"].iloc[start : h_end + 1].tolist(),
        "future_times": df["time"].iloc[f_start : f_end + 1].tolist(),
        "history_speed": df["wind_speed_true"].iloc[start : h_end + 1].to_numpy(dtype=float),
        "history_dir": df["wind_dir_true"].iloc[start : h_end + 1].to_numpy(dtype=float),
    }


def window_scores(wid: int) -> dict:
    p = preds[preds["window_id"] == wid].sort_values("future_step")
    pred_uv = p[["pred_u", "pred_v"]].to_numpy(dtype=float)
    pers_uv = p[["pers_u", "pers_v"]].to_numpy(dtype=float)
    true_uv = p[["true_u", "true_v"]].to_numpy(dtype=float)
    return {
        "model": metrics_mod.speed_metrics(pred_uv, true_uv),
        "persistence": metrics_mod.speed_metrics(pers_uv, true_uv),
    }


def speed_chart(info: dict, p: pd.DataFrame) -> alt.LayerChart:
    rows = []
    for i, t in enumerate(info["history_times"]):
        rows.append(
            {
                "step_idx": i,
                "time": t,
                "series": "历史观测（输入）",
                "speed": float(info["history_speed"][i]),
            }
        )
    last_hist = float(info["history_speed"][-1])
    for name, col in [
        ("真实未来", "true_speed"),
        ("WindFormer", "pred_speed"),
        ("持续性基线", "pers_speed"),
    ]:
        rows.append({"step_idx": T - 1, "time": info["history_times"][-1], "series": name, "speed": last_hist})
        for j, r in enumerate(p.itertuples(index=False)):
            rows.append(
                {
                    "step_idx": T + j,
                    "time": info["future_times"][j],
                    "series": name,
                    "speed": float(getattr(r, col)),
                }
            )
    plot_df = pd.DataFrame(rows)
    order = ["历史观测（输入）", "真实未来", "WindFormer", "持续性基线"]
    palette = ["#2563eb", "#111827", "#ea580c", "#9ca3af"]

    line = (
        alt.Chart(plot_df)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X(
                "step_idx:Q",
                title="时间步（约 2 秒/步；竖线右侧为未来 6 步）",
                axis=alt.Axis(values=list(range(0, T + K)), labelAngle=0),
            ),
            y=alt.Y("speed:Q", title="风速 (m/s)", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "series:N",
                title=None,
                sort=order,
                scale=alt.Scale(domain=order, range=palette),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=[
                alt.Tooltip("time:N", title="时刻"),
                alt.Tooltip("series:N", title="序列"),
                alt.Tooltip("speed:Q", title="风速 m/s", format=".2f"),
            ],
        )
    )
    points = (
        alt.Chart(plot_df[plot_df["series"] != "历史观测（输入）"])
        .mark_point(filled=True, size=46)
        .encode(
            x="step_idx:Q",
            y="speed:Q",
            color=alt.Color("series:N", sort=order, scale=alt.Scale(domain=order, range=palette), legend=None),
            tooltip=["time:N", "series:N", alt.Tooltip("speed:Q", format=".2f")],
        )
    )
    rule = (
        alt.Chart(pd.DataFrame({"x": [T - 0.5]}))
        .mark_rule(strokeDash=[5, 4], color="#9ca3af")
        .encode(x="x:Q")
    )
    return alt.layer(line, points, rule).properties(height=350)


# ---------------- 侧边栏 ----------------
with st.sidebar:
    st.header("🗂️ 数据与模型")
    st.markdown(f"**数据**：`wind_sample.csv`，{len(df)} 条 / {df['session'].nunique()} 段采集")
    st.markdown(f"**窗口**：历史 {T} 步（24s）→ 未来 {K} 步（12s）")
    st.markdown(
        f"**模型**：WindFormer，{m['model']['params']:,} 参数，残差输出，"
        f"按验证集风速 RMSE 选模（最佳 epoch {best_epoch}）"
    )
    st.markdown(f"**评测**：{m['split']['test']} 个测试窗口（会话 1 + 2）")
    st.divider()
    st.caption(
        "边界：本 Demo 只还原比赛原型中的单点短时风速预测部分；"
        "不包含超声波采集、卡尔曼降噪、LoRa、伸缩机构、多节点组网。"
    )
    st.link_button("GitHub 仓库", REPO_URL, width="stretch")

st.title("🌬️ WindFormer · 无人机低空风场短时预测")
st.caption(
    "由团队比赛原型（Gitee）整理重构：单点 2 秒采样风场序列 → 未来 12 秒风矢量预测。"
    "包含数据切分、训练、逐窗口评测与可复现实验记录。"
)

st.info(
    "**结果先说清楚**：数据只有 481 条、约 16 分钟，12 秒预测里「持续性基线」非常强。"
    f"整理后的 WindFormer 测试集风速 RMSE **{mt['speed_rmse']:.3f} m/s**，"
    f"持续性基线 **{pt['speed_rmse']:.3f} m/s**，两者基本持平；"
    "这个 Demo 的价值在可复现的数据管线、干净切分、训练与评测，而不是宣称模型显著领先。"
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("数据记录", f"{len(df)} 条", f"{df['session'].nunique()} 段采集")
c2.metric("测试窗口", f"{m['split']['test']} 个", "会话内按时间切分")
c3.metric("WindFormer 测试 RMSE", f"{mt['speed_rmse']:.3f} m/s", f"MAE {mt['speed_mae']:.3f}")
c4.metric(
    "持续性基线 RMSE",
    f"{pt['speed_rmse']:.3f} m/s",
    f"差值 {mt['speed_rmse'] - pt['speed_rmse']:+.3f} m/s",
    delta_color="off",
)

tab_play, tab_eval, tab_data, tab_model = st.tabs(
    ["预测回放", "模型评估", "数据与口径", "模型与复现"]
)

# ---------------- 1. 预测回放 ----------------
with tab_play:
    labels = {}
    for wid in test_windows:
        info = window_info(wid)
        labels[wid] = (
            f"#{wid} · 会话{info['session']} · 历史 {info['history_times'][0]}–{info['history_times'][-1]}"
            f" → 预测 {info['future_times'][0]}–{info['future_times'][-1]}"
        )
    left, right = st.columns([3, 2])
    with left:
        wid = st.selectbox(
            "选一个测试窗口（只来自测试集，模型训练时没见过）",
            options=test_windows,
            format_func=lambda x: labels[x],
        )
    info = window_info(wid)
    p = preds[preds["window_id"] == wid].sort_values("future_step").reset_index(drop=True)
    scores = window_scores(wid)

    with right:
        st.caption("该窗口 6 步综合误差")
        st.markdown(
            f"**WindFormer**：RMSE {scores['model']['speed_rmse']:.2f} m/s · "
            f"MAE {scores['model']['speed_mae']:.2f} · 风向 {scores['model']['dir_mae']:.1f}°<br>"
            f"**持续性基线**：RMSE {scores['persistence']['speed_rmse']:.2f} m/s · "
            f"MAE {scores['persistence']['speed_mae']:.2f} · 风向 {scores['persistence']['dir_mae']:.1f}°",
            unsafe_allow_html=True,
        )

    st.altair_chart(speed_chart(info, p), width="stretch")
    st.caption(
        "蓝线是模型实际看到的 12 步历史；竖线右侧分别是真实未来、WindFormer 预测和持续性基线。"
        "三条未来曲线从历史最后一点接出，因此起点相同。"
    )

    detail = pd.DataFrame(
        {
            "步": p["future_step"].astype(int),
            "时刻": p["future_time"],
            "真实风速": p["true_speed"].round(2),
            "WindFormer 风速": p["pred_speed"].round(2),
            "持续性风速": p["pers_speed"].round(2),
            "真实风向°": p["true_dir"].round(1),
            "WindFormer 风向°": p["pred_dir"].round(1),
            "风向误差°": p["pred_dir_err"].round(1),
            "持续性风向°": p["pers_dir"].round(1),
        }
    )
    st.markdown("**未来 6 步明细**")
    st.dataframe(detail, hide_index=True, width="stretch")

    with st.expander("✍️ 自定义最近 12 步历史，跑一次真实模型推理"):
        default_text = "\n".join(
            f"{s:.2f}, {d:.1f}" for s, d in zip(info["history_speed"], info["history_dir"])
        )
        st.caption("每行 `风速(m/s), 风向(度)`，必须正好 12 行。模型是残差结构，所以预测会以你输入的最后一步为起点做修正。")
        text = st.text_area("历史序列", value=default_text, height=250, key=f"custom_{wid}")
        if st.button("用这 12 步跑预测", key=f"run_custom_{wid}"):
            try:
                rows = []
                for line in text.strip().splitlines():
                    if not line.strip():
                        continue
                    parts = line.replace("，", ",").replace("\t", ",").split(",")
                    if len(parts) != 2:
                        raise ValueError(f"这一行格式不对: {line}")
                    rows.append([float(parts[0]), float(parts[1])])
                if len(rows) != T:
                    raise ValueError(f"需要正好 {T} 行，当前 {len(rows)} 行")
                arr = np.asarray(rows, dtype=float)
                if (arr[:, 0] < 0).any() or (arr[:, 0] > 60).any():
                    raise ValueError("风速需在 0–60 m/s")
                pred_uv = predictor.predict_history(arr[:, 0], arr[:, 1])
                sp, di = uv_to_speed_dir(pred_uv[:, 0], pred_uv[:, 1])
                out = pd.DataFrame(
                    {
                        "步": range(1, K + 1),
                        "预测风速 m/s": np.round(sp, 2),
                        "预测风向°": np.round(di, 1),
                        "预测 u": np.round(pred_uv[:, 0], 2),
                        "预测 v": np.round(pred_uv[:, 1], 2),
                    }
                )
                st.success("模型推理完成（真实 checkpoint 前向一次）")
                st.dataframe(out, hide_index=True, width="stretch")
            except Exception as e:  # noqa: BLE001
                st.error(f"输入无法解析：{e}")

# ---------------- 2. 模型评估 ----------------
with tab_eval:
    st.markdown("#### 测试集指标（69 个窗口，会话 1 与 2 各自的后 15%）")
    comp = pd.DataFrame(
        [
            ("风速 RMSE (m/s)", mt["speed_rmse"], pt["speed_rmse"]),
            ("风速 MAE (m/s)", mt["speed_mae"], pt["speed_mae"]),
            ("风速偏差 bias (m/s)", mt["speed_bias"], pt["speed_bias"]),
            ("风速 R²", mt["speed_r2"], pt["speed_r2"]),
            ("风向平均误差 (°)", mt["dir_mae"], pt["dir_mae"]),
            ("风向中位误差 (°)", mt["dir_median"], pt["dir_median"]),
        ],
        columns=["指标", "WindFormer", "持续性基线"],
    )
    comp["差值"] = comp["WindFormer"] - comp["持续性基线"]
    st.dataframe(
        comp.style.format({"WindFormer": "{:.3f}", "持续性基线": "{:.3f}", "差值": "{:+.3f}"}),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "口径：风速 RMSE/MAE 基于 u、v 合成风速；风向误差是环形角度差的平均/中位数（已剔除真实风速 < 0.5 m/s 的静风点）。"
        "R² 是相对测试集平均风速的拟合优度，短时预测的 R² 为负很常见，不代表代码算错。"
    )

    per_model = pd.DataFrame(m["per_horizon"]["model"]).assign(模型="WindFormer")
    per_pers = pd.DataFrame(m["per_horizon"]["persistence"]).assign(模型="持续性基线")
    per_all = pd.concat([per_model, per_pers], ignore_index=True)

    left, right = st.columns(2)
    with left:
        st.markdown("**随预测步长变化的 RMSE（未来 2s → 12s）**")
        ch = (
            alt.Chart(per_all)
            .mark_line(point=True, strokeWidth=2.5)
            .encode(
                x=alt.X("step:Q", title="未来第几步（每步约 2 秒）", axis=alt.Axis(values=list(range(1, K + 1)))),
                y=alt.Y("speed_rmse:Q", title="风速 RMSE (m/s)", scale=alt.Scale(zero=False)),
                color=alt.Color(
                    "模型:N",
                    title=None,
                    scale=alt.Scale(domain=["WindFormer", "持续性基线"], range=["#ea580c", "#6b7280"]),
                    legend=alt.Legend(orient="top"),
                ),
                tooltip=["模型:N", alt.Tooltip("step:Q", title="步"), alt.Tooltip("speed_rmse:Q", format=".3f")],
            )
            .properties(height=300)
        )
        st.altair_chart(ch, width="stretch")
    with right:
        st.markdown("**训练曲线：复合 loss 与物理单位 val RMSE**")
        loss_long = history.melt(
            id_vars="epoch",
            value_vars=["train_loss", "val_loss"],
            var_name="曲线",
            value_name="loss",
        )
        loss_long["曲线"] = loss_long["曲线"].map({"train_loss": "训练 loss", "val_loss": "验证 loss"})
        ch2 = (
            alt.Chart(loss_long)
            .mark_line(strokeWidth=2)
            .encode(
                x=alt.X("epoch:Q", title="epoch"),
                y=alt.Y("loss:Q", title="loss"),
                color=alt.Color(
                    "曲线:N",
                    title=None,
                    scale=alt.Scale(domain=["训练 loss", "验证 loss"], range=["#2563eb", "#ea580c"]),
                    legend=alt.Legend(orient="top"),
                ),
                tooltip=["epoch:Q", "曲线:N", alt.Tooltip("loss:Q", format=".4f")],
            )
            .properties(height=300)
        )
        st.altair_chart(ch2, width="stretch")
        st.caption(
            f"训练跑 {m['model']['epochs_run']} 个 epoch 后早停；按验证集风速 RMSE 选出的最佳模型在 epoch {best_epoch}。"
        )

    st.markdown("**和原始 Gitee 产出的对照（仅作量级参考）**")
    st.markdown(
        "- 原仓库自带的 `output/predictions.csv`（71 个测试窗口，原切分）：风速 RMSE 1.48 m/s、MAE 1.17 m/s、预测平均风速 1.79（真实 2.88）。\n"
        "- 本仓库整理后（69 个测试窗口，会话分层切分）：风速 RMSE 1.20 m/s、MAE 0.88 m/s；持续性基线 1.20 / 0.88。\n"
        "- 说明：切分方式不同不能直接比大小，但能看出原型的训练/还原问题（预测整体偏低、测试 RMSE 高于持续性基线）。"
    )

# ---------------- 3. 数据与口径 ----------------
with tab_data:
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("记录数", f"{len(df)}")
    d2.metric("采集会话", f"{df['session'].nunique()} 段")
    d3.metric("记录时长", "约 16 分钟", "两段 12:25–12:30 / 12:40–12:41")
    d4.metric("真实风速均值", f"{df['wind_speed_true'].mean():.2f} m/s", f"范围 {df['wind_speed_true'].min():.1f}–{df['wind_speed_true'].max():.1f}")

    st.markdown("**完整风速序列（按采集会话着色；两段之间有 10 分钟断档）**")
    df_plot = df.copy()
    df_plot["row"] = np.arange(len(df_plot))
    ch3 = (
        alt.Chart(df_plot)
        .mark_line(strokeWidth=1.6)
        .encode(
            x=alt.X("row:Q", title="采样序号（每行约 2 秒）"),
            y=alt.Y("wind_speed_true:Q", title="真实风速 (m/s)", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "session:N",
                title="会话",
                scale=alt.Scale(domain=[1, 2], range=["#2563eb", "#0d9488"]),
            ),
            tooltip=[
                alt.Tooltip("time:N", title="时刻"),
                alt.Tooltip("session:N", title="会话"),
                alt.Tooltip("wind_speed_true:Q", title="真实风速", format=".2f"),
                alt.Tooltip("wind_dir_true:Q", title="真实风向", format=".1f"),
            ],
        )
        .properties(height=280)
    )
    st.altair_chart(ch3, width="stretch")

    left, right = st.columns([1, 1])
    with left:
        st.markdown("**字段说明（已脱敏）**")
        fields = pd.DataFrame(
            [
                ("time", "时刻（时:分:秒）", "仅作索引展示，不进模型"),
                ("session", "采集会话编号（1 / 2）", "窗口按会话分别构造，不跨 10 分钟断档"),
                ("wind_speed_true / wind_dir_true", "真实风速 (m/s) / 真实风向 (°)", "模型输入与预测目标都来自它"),
                ("wind_speed_meas / wind_dir_meas", "设备实测风速 / 风向", "保留用于对照，本版模型未使用"),
                ("temperature / humidity / pressure", "温度 ℃ / 湿度 % / 气压 hPa", "保留，本版模型未使用"),
                ("rel_x_m / rel_y_m", "相对首条记录的位移 (m)", "绝对经纬度已移除，只保留相对位置"),
            ],
            columns=["字段", "含义", "用途"],
        )
        st.dataframe(fields, hide_index=True, width="stretch")
    with right:
        st.markdown("**数据质量与口径约定**")
        st.markdown(
            "- 原始 CSV 54 列，其中大量列全为 `-`；本仓库只保留 `time / 实测风 / 真实风 / 温湿压 / 相对位置`。\n"
            "- 真实风速最小值 0.0 m/s（8 条 < 0.5 m/s），静风时风向不稳定；风向误差统计会剔除这些点，单窗口页面仍按实际值展示。\n"
            "- 两段采集之间存在 10 分钟断档；窗口按 `session` 分段构造，**不跨段**，也不打乱时间顺序。\n"
            "- 采样间隔多数 2 秒；12:40:35–36 出现同一秒多条记录（设备高频/同秒记录），按行顺序作为连续时间步处理。\n"
            "- 标准化（Z-Score）只在训练窗口上拟合，再应用到验证/测试，避免泄漏。"
        )
        st.markdown("**风矢量换算**")
        st.code(
            "u = -speed * sin(dir)   # 东向分量，东为正\n"
            "v = -speed * cos(dir)   # 北向分量，北为正\n"
            "speed = sqrt(u^2 + v^2)\n"
            "dir   = atan2(-u, -v) % 360   # 气象来向，0°=北，90°=东",
            language=None,
        )

# ---------------- 4. 模型与复现 ----------------
with tab_model:
    st.markdown("**WindFormer 结构（整理自比赛原型 wind.py / train.py）**")
    st.code(
        "输入 [B, 12, 1, 6]  (x, y, z, u, v, w)\n"
        "  → WindInputEmbedding          整体投影 + 坐标/风矢量双分支融合\n"
        "  → SpatioTemporalPositionalEncoding   时间/空间可学习嵌入 + 正弦编码\n"
        "  → TransformerEncoder × 2      4 头自注意力，Pre-LN，GELU\n"
        "  → 全局池化 → MLP 预测头      输出 [B, 6, 1, 3]\n"
        "  → 残差连接：未来 [u, v] = 历史最后一步 [u, v] + 模型修正\n"
        "  → 输出 [B, 6, 1, 3]",
        language=None,
    )
    st.caption("残差连接是本仓库相对原型的训练稳定性改动：输出层零初始化，训练起点就是持续性基线；w 保持预测但数据中恒为 0。")

    c = m["model"]["config"]
    cfg_df = pd.DataFrame(
        [
            ("input_dim / 特征", f"{c['input_dim']} → [x, y, z, u, v, w]"),
            ("input_time_steps", f"{c['input_time_steps']} 步（约 24 秒）"),
            ("future_steps", f"{c['future_steps']} 步（约 12 秒）"),
            ("spatial_points", f"输入 {c['input_spatial_points']} / 输出 {c['output_spatial_points']}（单点）"),
            ("d_model / nhead / layers", f"{c['d_model']} / {c['nhead']} / {c['num_encoder_layers']}"),
            ("dim_feedforward / dropout", f"{c['dim_feedforward']} / {c['dropout']}"),
            ("参数量", f"{m['model']['params']:,}"),
            ("训练轮次 / 最佳 epoch", f"{m['model']['epochs_run']} / {best_epoch}（按 val RMSE 选模）"),
            ("随机种子 / 训练耗时", f"{m['model']['seed']} / {m['model']['train_seconds']} s（CPU）"),
        ],
        columns=["项", "设置"],
    )
    st.dataframe(cfg_df, hide_index=True, width="stretch")

    st.markdown("**整理时相对原 Gitee 原型修复/补充了什么**")
    st.markdown(
        "- **仓库清理**：去掉 `.idea/`、`__pycache__`、空 README、草稿文件与 16MB 权重；只保留代码、481 行清洗数据和 464KB 可复现 checkpoint。\n"
        "- **模型去重**：原 `wind.py` 与 `train.py` 各写了一份 WindFormer；合并为 `app/model.py`，删除未使用的重复测试代码。\n"
        "- **修复窗口跨断档**：原代码把所有行拼在一起滑窗，窗口会跨过 10 分钟断档；改为按 `session` 分段滑窗。\n"
        "- **修复切分与归一化**：按会话分层、会话内时间 70/15/15 切分；标准化只在训练窗口拟合；校验/测试不再泄漏统计量。\n"
        "- **修复训练目标错位**：原脚本用复合 loss 选模，和物理风速 RMSE 方向会背离；本仓库按验证集风速 RMSE 保存最佳模型，并输出逐窗口/逐未来步预测明细。\n"
        "- **补齐评测**：增加持续性基线、分步误差、环形风向误差（低风速掩码）、风速偏差/R²；页面与 README 同步说明口径。\n"
        "- **工程化**：训练/推理 CLI、Streamlit 演示、单元测试、3 分钟演示脚本与面试问答。"
    )

    st.markdown("**明确的边界（避免被追问时说大话）**")
    st.markdown(
        "- 这是**单点、短时**风场预测原型：481 条记录、约 16 分钟、12 步（24s）→ 6 步（12s）。\n"
        "- 不是比赛系统整机：不包含 STM32C0 超声波采集、伸缩机构、卡尔曼降噪、LoRa、Mesh 组网、4D 多节点重构。\n"
        "- 输入建模只用了真实风速/风向派生的 u、v（位置恒定、z/w 为常数）；实测风、温湿压字段保留但未进模型。\n"
        "- 结论不夸大：12 秒预测的持续性基线很强，本模型与基线基本持平；要体现模型价值需要更长、多工况、多节点数据。"
    )
    st.markdown("**复现**")
    st.code(
        "pip install -r requirements.txt\n"
        "python -m app.train            # 约 10 秒 CPU，产出 outputs/\n"
        "streamlit run app/streamlit_app.py\n"
        "pytest -q",
        language="bash",
    )
