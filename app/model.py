"""WindFormer：面向单点/多点风场序列的时空 Transformer。

来源：由比赛 Gitee 原型的 wind.py（WindFormer）整理而来，保留
「输入嵌入 → 时空位置编码 → Transformer 编码器 → 预测头」四段结构，
并做了两处训练工程上的调整：
1. 去掉预测头固定乘 10/2 的 wind_scale，输出直接回归；
2. 默认启用残差预测：预测 = 历史最后一步观测 + 模型输出修正，
   输出层零初始化，训练起点等价于持续性基线，模型只学“修正量”。

输入:  x [B, T, S, 6] = [x, y, z, u, v, w]（单点场景 S=1）
输出:  y [B, K, S_out, 3] = 未来 K 步 [u, v, w]
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class WindFormerConfig:
    input_dim: int = 6
    input_time_steps: int = 12
    input_spatial_points: int = 1
    future_steps: int = 6
    output_spatial_points: int = 1
    d_model: int = 64
    nhead: int = 4
    num_encoder_layers: int = 2
    dim_feedforward: int = 128
    dropout: float = 0.15
    max_time_steps: int = 64
    max_spatial_points: int = 8
    residual: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "WindFormerConfig":
        allowed = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in allowed})


class SpatioTemporalPositionalEncoding(nn.Module):
    """可学习的时间/空间位置嵌入 + 固定正弦时间位置编码。"""

    def __init__(
        self,
        d_model: int,
        max_time_steps: int = 64,
        max_spatial_points: int = 8,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(dropout)
        self.time_pos_embed = nn.Embedding(max_time_steps, d_model)
        self.spatial_pos_embed = nn.Embedding(max_spatial_points, d_model)

        pe = torch.zeros(max_time_steps, d_model)
        position = torch.arange(0, max_time_steps, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: d_model // 2])
        self.register_buffer("sinusoidal_pe", pe, persistent=False)

    def forward(
        self, x: torch.Tensor, time_idx: torch.Tensor, spatial_idx: torch.Tensor
    ) -> torch.Tensor:
        t_emb = self.time_pos_embed(time_idx)
        s_emb = self.spatial_pos_embed(spatial_idx)
        t_sin = self.sinusoidal_pe[time_idx % self.sinusoidal_pe.shape[0]]
        return self.dropout(x + t_emb + s_emb + t_sin)


class WindInputEmbedding(nn.Module):
    """[..., 6] -> d_model：整体投影 + 坐标/风矢量分支融合。"""

    def __init__(self, input_dim: int = 6, d_model: int = 64, dropout: float = 0.1):
        super().__init__()
        if input_dim != 6:
            raise ValueError("WindInputEmbedding 固定接收 6 维特征 [x, y, z, u, v, w]")
        self.coord_proj = nn.Linear(3, d_model)
        self.wind_proj = nn.Linear(3, d_model)
        self.projection = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.projection(x)
        fused = self.fusion(
            torch.cat([self.coord_proj(x[..., :3]), self.wind_proj(x[..., 3:])], dim=-1)
        )
        return out + fused


class WindPredictionHead(nn.Module):
    """对编码序列做全局池化，再用 MLP 直接输出未来 K 步风矢量。"""

    def __init__(
        self,
        d_model: int,
        future_steps: int,
        num_output_points: int = 1,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.future_steps = future_steps
        self.num_output_points = num_output_points
        self.output_dim = future_steps * num_output_points * 3
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.output_dim),
        )

    def forward(self, encoded: torch.Tensor) -> torch.Tensor:
        pooled = encoded.mean(dim=1)  # [B, D]
        out = self.mlp(pooled)  # [B, K * S_out * 3]
        return out.view(encoded.shape[0], self.future_steps, self.num_output_points, 3)


class WindFormer(nn.Module):
    def __init__(self, config: WindFormerConfig | None = None, **kwargs):
        super().__init__()
        if config is None:
            config = WindFormerConfig(**kwargs)
        elif kwargs:
            raise ValueError("请只传 config 或关键字参数之一")
        self.config = config

        self.input_embedding = WindInputEmbedding(
            input_dim=config.input_dim, d_model=config.d_model, dropout=config.dropout
        )
        self.pos_encoding = SpatioTemporalPositionalEncoding(
            d_model=config.d_model,
            max_time_steps=config.max_time_steps,
            max_spatial_points=config.max_spatial_points,
            dropout=config.dropout,
        )
        layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.nhead,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=config.num_encoder_layers, enable_nested_tensor=False
        )
        self.prediction_head = WindPredictionHead(
            d_model=config.d_model,
            future_steps=config.future_steps,
            num_output_points=config.output_spatial_points,
            hidden_dim=config.dim_feedforward,
            dropout=config.dropout,
        )
        self._init_weights()
        if config.residual:
            self._zero_init_output()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _zero_init_output(self):
        """残差模式下把最后一层置零，使初始输出恰为持续性基线。"""
        last = self.prediction_head.mlp[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"输入应为 [B, T, S, 6]，当前 {tuple(x.shape)}")
        B, T, S, F_dim = x.shape
        if F_dim != self.config.input_dim:
            raise ValueError(f"特征维度应为 {self.config.input_dim}，当前 {F_dim}")

        x_flat = x.reshape(B, T * S, F_dim)
        emb = self.input_embedding(x_flat)

        time_idx = (
            torch.arange(T, device=x.device).unsqueeze(0).unsqueeze(-1).expand(B, T, S)
        ).reshape(B, T * S)
        spatial_idx = (
            torch.arange(S, device=x.device).unsqueeze(0).unsqueeze(0).expand(B, T, S)
        ).reshape(B, T * S)

        emb = self.pos_encoding(emb, time_idx, spatial_idx)
        encoded = self.encoder(emb)
        out = self.prediction_head(encoded)  # [B, K, S_out, 3]

        if self.config.residual:
            last_uv = x[:, -1, 0, 3:5]  # [B, 2]
            base = last_uv[:, None, None, :].expand(B, self.config.future_steps, 1, 2)
            out = out.clone()
            out[..., :2] = out[..., :2] + base
        return out

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class WindPredictionLoss(nn.Module):
    """MSE + 风向余弦 + 风速幅值损失（均在标准化空间计算）。"""

    def __init__(self, alpha: float = 0.2, beta: float = 0.2):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.mse = nn.MSELoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> dict:
        mse_loss = self.mse(pred, target)

        pred_uv = pred[..., :2]
        target_uv = target[..., :2]
        pred_norm = F.normalize(pred_uv + 1e-8, dim=-1)
        target_norm = F.normalize(target_uv + 1e-8, dim=-1)
        dir_loss = (1.0 - (pred_norm * target_norm).sum(dim=-1)).mean()

        pred_mag = torch.sqrt((pred**2).sum(dim=-1) + 1e-8)
        target_mag = torch.sqrt((target**2).sum(dim=-1) + 1e-8)
        mag_loss = self.mse(pred_mag, target_mag)

        total = mse_loss + self.alpha * dir_loss + self.beta * mag_loss
        return {
            "loss": total,
            "mse": mse_loss.detach(),
            "direction": dir_loss.detach(),
            "magnitude": mag_loss.detach(),
        }
