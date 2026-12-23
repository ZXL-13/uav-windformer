# 🌬️ WindFormer · 无人机低空风场短时预测 Demo

把团队比赛期间的 Gitee 原型整理成一个**可复现、可检查、能讲清楚**的风场短时预测项目：

> 单点 2 秒采样风场序列 → 未来 12 秒风矢量预测  
> 数据 481 条 / 2 段采集 / 约 16 分钟；输入 12 步（24s）→ 输出 6 步（12s）

包含数据清洗、按会话切分、WindFormer 训练、逐窗口评测、Streamlit 演示与 27 个 pytest 测试。

---

## 结果

测试集：69 个窗口 / 414 个未来时刻（会话 1、2 各自按时间留出的后 15%）。

| 方法 | 风速 RMSE (m/s) | 风速 MAE (m/s) | 风向平均误差 | 风向中位误差 |
|---|---:|---:|---:|---:|
| **WindFormer（整理后）** | **1.200** | **0.877** | 27.5° | **5.6°** |
| 持续性基线（未来 = 历史最后一步） | 1.201 | 0.878 | 27.5° | 5.7° |
| Gitee 原型自带 `predictions.csv`（71 窗口，原切分，仅作量级参考） | 1.48 | 1.17 | 52.4° | 48.0° |

**结论：**

- 12 秒预测里，持续性基线非常强；整理后的 WindFormer 与它基本持平（分步 RMSE 差都 < 0.01 m/s）。
- Gitee 原型原脚本的测试 RMSE 1.48、预测平均风速 1.79 m/s（真实 2.88），存在系统性偏低、预测方差坍缩的问题。
- 本仓库的重点是把原型**整理成可复现的工程**：修复滑窗跨断档、切分/归一化、验证集选模指标等问题，补上持续性基线与分步误差，并如实报告。  
  要显著超过持续性基线，需要更长、多工况、多节点的数据；481 条 / 16 分钟不够。

---

## 这个 Demo 里能看什么

打开页面有四个页签：

1. **预测回放**：从 69 个测试窗口任选一个；看 12 步历史 + 未来 6 步（真实 / WindFormer / 持续性）风速曲线和逐步明细；可以在文本框里改最近 12 步 `风速, 风向`，点击按钮真实调用 checkpoint 推理一次。
2. **模型评估**：WindFormer 与持续性基线的总指标表、分步 RMSE 曲线、训练/验证 loss 曲线、与原始 Gitee 产出的对照。
3. **数据与口径**：481 条完整风速序列（按采集会话着色）、字段说明、风速矢量换算公式、低风速与断档处理。
4. **模型与复现**：WindFormer 结构、超参数、相对原型改了什么、边界、一键复现命令。

---

## 快速开始

```bash
git clone https://github.com/ZXL-13/uav-windformer.git
cd uav-windformer
pip install -r requirements.txt
streamlit run app/streamlit_app.py     # 打开 http://localhost:8501

python -m app.train                    # 可选：重训，约 10 秒 CPU，覆盖 outputs/
pytest -q                              # 27 个测试（含 Streamlit 渲染测试）
```

- 仓库已带训练好的 464 KB checkpoint `outputs/windformer.pt`，clone 后**不用先训练**也能打开界面。
- 安装 torch 较慢时可用 CPU wheel 源：`pip install torch --index-url https://download.pytorch.org/whl/cpu`。
- 默认用 CPU，不需要 GPU。

---

## 数据

文件：`data/wind_sample.csv`（481 行 × 11 列）

| 字段 | 含义 | 说明 |
|---|---|---|
| `time` | 时刻（时:分:秒） | 仅展示 / 对齐，不进模型 |
| `session` | 采集会话 | 1：12:25:03–12:30:47（173 行）；2：12:40:33–12:41:04（308 行） |
| `wind_speed_true` / `wind_dir_true` | 真实风速 / 风向 | 模型输入与预测目标来源 |
| `wind_speed_meas` / `wind_dir_meas` | 设备实测风速 / 风向 | 保留对照，本版模型未使用 |
| `temperature` / `humidity` / `pressure` | 温度 / 湿度 / 气压 | 保留，本版模型未使用 |
| `rel_x_m` / `rel_y_m` | 相对首条记录的位移（米） | **绝对经纬度已移除**，只保留相对位置 |

要点：

- 原始导出 54 列，大部分为 `-`；本仓库只保留上表 11 列，清洗后无缺失。
- 两段采集中间有 **约 10 分钟断档**（586 秒）；窗口按 `session` 分段构造，**不跨段**。
- 采样间隔多数 2 秒；`12:40:35–36` 存在同一秒多条记录，按记录顺序作为连续时间步处理。
- 真实风速范围 0–5.4 m/s，均值 2.49 m/s；其中 8 行 < 0.5 m/s（静风），风向误差统计会排除这些点，但单窗口页面仍按实际值展示。
- 数据来自团队比赛原型的单点气象站导出；代码整理时做了字段精简与位置脱敏。

---

## 方法与口径

### 特征与窗口

- 风矢量：`u = -speed * sin(dir)`，`v = -speed * cos(dir)`（气象来向，0°=北、90°=东）
- 模型输入 6 维：`[x, y, z, u, v, w]`；单点场景下 `x/y` 为相对位置，`z=100 m` 为高度占位，`w=0`（无垂直测风数据）
- 每段采集内滑窗：12 步历史 → 6 步未来；共 **447** 个窗口（会话 1：156，会话 2：291）
- 切分：**按会话分层，会话内按时间顺序 70/15/15** → train 312 / val 66 / test 69；不打乱、不跨会话
- Z-Score 标准化只在训练窗口上拟合，再应用到验证/测试，避免信息泄漏

### 模型

```
输入 [B, 12, 1, 6]  (x, y, z, u, v, w)
  → 输入嵌入（整体投影 + 坐标/风矢量双分支）
  → 时空位置编码（时间/空间可学习嵌入 + 正弦编码）
  → TransformerEncoder × 2（4 头，Pre-LN，GELU）
  → 全局平均池化 → MLP 预测头 [B, 6, 1, 3]
  → 残差连接：未来 [u,v] = 历史最后一步 [u,v] + 模型修正
```

- 配置：`d_model=64, nhead=4, layers=2, dim_feedforward=128, dropout=0.15`
- 参数量：**112,978**；训练：26 个 epoch 早停，最佳 epoch 1（按验证集风速 RMSE 选模），CPU 约 6.3 秒
- 损失：标准化空间 `MSE + 0.2 × 风向余弦损失 + 0.2 × 风速幅值损失`
- 残差输出层零初始化：训练起点等价于持续性基线，模型只学“修正量”

### 评测

- 风速 RMSE / MAE / 偏差：`pred_speed = ||[u,v]||` 与真实风速对比
- 风向误差：环形角度差的平均 / 中位数；真实风速 < 0.5 m/s 的样本不参与风向统计
- 持续性基线：直接把历史最后一步 `(u,v)` 复制到未来 6 步
- 逐窗口、逐未来步的预测明细在 `outputs/predictions.csv`，汇总指标在 `outputs/metrics.json`

---

## 相对 Gitee 原型改了什么

| 原型问题 | 本仓库处理 |
|---|---|
| 仓库有 `.idea`、`__pycache__`、空 README、草稿文件、16 MB 权重 | 清理为代码 / 数据 / 评测 / 文档结构；重训得到 464 KB checkpoint |
| `wind.py` 与 `train.py` 各写了一份 WindFormer | 合并为 `app/model.py`，删除重复实现 |
| 所有行拼在一起滑窗，窗口跨过 10 分钟断档 | 按 `session` 分段滑窗，窗口不跨段 |
| 全局拼接后切分，测试集全部来自后一段高风速时段 | 按会话分层、会话内时间顺序切分，两段都进入 train/val/test |
| 标准化统计量来自整段特征（含验证/测试时段） | 只在训练窗口上拟合 scaler |
| 用复合 val loss 选模，与物理风速 RMSE 方向不一致 | 按验证集风速 RMSE 保存最佳模型，并输出逐窗口/逐步指标 |
| 预测头固定乘 10 / 2 的缩放，训练不稳 | 去掉 `wind_scale`，改为残差输出 + 零初始化 |
| 没有基线、没有分步误差、没有测试 | 增加持续性基线、分步误差、27 个 pytest 与 Streamlit 演示 |

> 关于 checkpoint：Gitee 上原有的 16 MB `output/best_model.pth` 大文件匿名下载被限制（403）；本仓库用**同一份数据、同一模型结构、固定随机种子 42** 重训得到 464 KB 版本，表中“Gitee 原型自带 predictions.csv”一行来自原仓库留下的预测结果文件，仅用于对照。

---

## 已知限制

- **单点、短时**：481 条记录 / 约 16 分钟 / 12 秒预测步长；不是论文里的 4D 多节点系统，也没有做多节点组网、空间插值。
- **不包含硬件链路**：没有 STM32C0 超声波采集、伸缩机构、卡尔曼降噪、LoRa 收发。
- **模型没有显著超过基线**：WindFormer 与持续性基线基本持平；这是当前数据条件下的真实结果。
- 模型只用了真实风速/风向派生的 `u/v`；实测风速/风向、温湿压字段保留但未入模；`w` 无观测、恒为 0。
- 测试集只有 69 个窗口、训练 312 个窗口，未做多随机种子 / 交叉验证；方向误差均值受个别窗口大误差影响明显。
- 风向在静风（< 0.5 m/s）时不稳定，已做掩码并在页面标注，但样本量仍小。

---

## 目录

```
uav-windformer/
├── app/
│   ├── data.py          # 读 CSV、清洗、u/v 特征、按会话滑窗、切分、标准化
│   ├── model.py         # WindFormer（嵌入/位置编码/编码器/预测头/损失）
│   ├── inference.py     # 数据准备、checkpoint 加载、单条与批量推理
│   ├── metrics.py       # 风速/风向指标、持续性基线、分步误差
│   ├── train.py         # 训练 + 早停 + 选模 + 测试集评测 + 产物输出
│   └── streamlit_app.py # 四页签演示界面
├── data/
│   └── wind_sample.csv  # 481 行清洗脱敏数据
├── outputs/
│   ├── windformer.pt          # 464 KB checkpoint（含配置与 scaler）
│   ├── metrics.json           # 测试集指标（模型 vs 持续性、分步）
│   ├── predictions.csv        # 69 窗口 × 6 步明细
│   ├── training_history.csv   # 每个 epoch 的 loss / val RMSE
│   └── run_config.json
├── tests/               # 27 个 pytest
├── docs/                # 3 分钟演示脚本 / 代码导读 / 面试问答
├── requirements.txt
├── pytest.ini
└── README.md
```

项目研究内容框架图

<img width="493" height="232" alt="image" src="https://github.com/user-attachments/assets/21ae3f7b-3999-4740-a851-c7a399cf7616" />

无人机超声波测风装置结构与实物图

<img width="1328" height="740" alt="image" src="https://github.com/user-attachments/assets/6e776e36-d543-4ee1-988e-9ace43bee902" />

地面站AI智能数据处理平台总体架构图

<img width="538" height="303" alt="image" src="https://github.com/user-attachments/assets/c9ab97a4-21fa-473d-b6d7-2bdec5abcce3" />

项目技术路线图

<img width="335" height="353" alt="image" src="https://github.com/user-attachments/assets/8826fcb9-e1ef-4276-9059-f8e957408477" />

基于Transformer的风场信号优化效果对比图

<img width="511" height="244" alt="image" src="https://github.com/user-attachments/assets/c63b51aa-4e2c-4431-89df-62023a030b39" />

---

## 来源与说明

- 原始代码与数据来自团队比赛期间的 Gitee 临时仓库 `Nifeng-CN/uav-transformer`；本仓库在其基础上重组目录、合并模型定义、重写数据管线与评测、补充演示界面与文档。
- 本仓库在 AI 编码工具辅助下整理重构；数据口径、切分方式、评测指标与结论如文中所述，所有结果均可用仓库内脚本复现。
- 原始数据中的绝对经纬度已转为相对位移，不对公众暴露具体采集位置。


