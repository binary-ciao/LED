"""
核心去噪模型 (Core Denoising Model)

这是扩散模型的核心网络，负责在每个去噪步骤中预测噪声。
给定带噪声的轨迹、时间步信息、以及上下文编码，输出预测的噪声。

架构：基于 Transformer 的时序去噪网络
- 使用 social_transformer 编码周围agent的上下文信息
- 使用 time embedding (beta, sin(beta), cos(beta)) 编码当前去噪步骤
- 通过 ConcatSquashLinear 动态调节每层的偏置和门控

作者: LED Team, CVPR 2023
"""

import math
import torch
import torch.nn as nn
from torch.nn import Module, Linear

from models.layers import PositionalEncoding, ConcatSquashLinear


class st_encoder(nn.Module):
    """
    时空编码器 (Spatio-Temporal Encoder)

    功能：将 (T, 2) 的轨迹编码为固定维度的特征向量

    结构：
    1. 空间卷积：1D Conv 作用于通道维度
    2. 时序编码：GRU 聚合时序信息

    输入: (batch_size, T, 2) = 历史轨迹
    输出: (batch_size, feature_dim) = 256维特征向量
    """

    def __init__(self):
        super().__init__()
        channel_in = 2      # 输入通道：x, y 坐标
        channel_out = 32    # 卷积输出通道
        dim_kernel = 3      # 卷积核大小
        self.dim_embedding_key = 256  # GRU 输出维度

        # 空间卷积：保留时间维度
        self.spatial_conv = nn.Conv1d(channel_in, channel_out, dim_kernel, stride=1, padding=1)
        # 时序编码：GRU 将 T×32 编码为 256 维
        self.temporal_encoder = nn.GRU(channel_out, self.dim_embedding_key, 1, batch_first=True)

        self.relu = nn.ReLU()

        self.reset_parameters()

    def reset_parameters(self):
        """使用 Kaiming 正态初始化权重，零初始化偏置"""
        nn.init.kaiming_normal_(self.spatial_conv.weight)
        nn.init.kaiming_normal_(self.temporal_encoder.weight_ih_l0)
        nn.init.kaiming_normal_(self.temporal_encoder.weight_hh_l0)
        nn.init.zeros_(self.spatial_conv.bias)
        nn.init.zeros_(self.temporal_encoder.bias_ih_l0)
        nn.init.zeros_(self.temporal_encoder.bias_hh_l0)

    def forward(self, X):
        """
        输入: X (b, T, 2) - batch个轨迹，每个轨迹T帧，每帧2坐标
        输出: (b, F) - batch个256维特征向量
        """
        # 转换维度以适应 Conv1d: (b, 2, T)
        X_t = torch.transpose(X, 1, 2)
        # 空间卷积 + ReLU: (b, 32, T)
        X_after_spatial = self.relu(self.spatial_conv(X_t))
        # 转换回: (b, T, 32)
        X_embed = torch.transpose(X_after_spatial, 1, 2)

        # GRU 时序编码，取最后隐状态
        output_x, state_x = self.temporal_encoder(X_embed)
        state_x = state_x.squeeze(0)  # (b, 256)

        return state_x


class social_transformer(nn.Module):
    """
    社会 Transformer 编码器

    功能：编码场景中所有agent的社交交互信息

    结构：
    1. Linear: 将 60 维 (10帧 × 6特征) 映射到 256 维
    2. Transformer Encoder (2层, 2头): 建模agent间的社交关系

    注意：这里处理的是单个agent的历史轨迹
    """

    def __init__(self):
        super(social_transformer, self).__init__()
        # 将 10帧 × 6特征 = 60 维映射到 256 维
        self.encode_past = nn.Linear(60, 256, bias=False)
        # Transformer Encoder: d_model=256, 2个attention头, feedforward=256
        self.layer = nn.TransformerEncoderLayer(d_model=256, nhead=2, dim_feedforward=256)
        self.transformer_encoder = nn.TransformerEncoder(self.layer, num_layers=2)

    def forward(self, h, mask):
        """
        输入:
        h: (batch_size, t, 2) - 历史轨迹
        mask: attention mask

        输出:
        h_feat: (batch_size, 1, 256) - 编码后的特征
        """
        # 展平并映射: (batch_size, 60) -> (batch_size, 256) -> (batch_size, 1, 256)
        h_feat = self.encode_past(h.reshape(h.size(0), -1)).unsqueeze(1)
        # 通过 Transformer: (batch_size, 1, 256)
        h_feat_ = self.transformer_encoder(h_feat, mask)
        # 残差连接
        h_feat = h_feat + h_feat_

        return h_feat


class TransformerDenoisingModel(Module):
    """
    Transformer 去噪模型

    核心扩散模型，在每个时间步 t 预测添加到数据中的噪声。

    输入:
    - x: 当前带噪声的轨迹 (batch_size, t_f, d_f)
    - beta: 当前时间步的 beta 值（噪声强度）
    - context: 编码的上下文信息 (batch_size, 1, 256)
    - mask: attention mask

    输出:
    - 预测的噪声 (batch_size, t_f, d_f)
    """

    def __init__(self, context_dim=256, tf_layer=2):
        """
        参数:
        context_dim: 上下文编码维度 (默认 256)
        tf_layer: Transformer 编码器层数 (默认 2)
        """
        super().__init__()

        # 编码器：社会信息编码
        self.encoder_context = social_transformer()

        # 位置编码：用于 Transformer 的时序位置信息
        # 输入维度是 2*context_dim 因为需要编码 time_emb + context
        self.pos_emb = PositionalEncoding(d_model=2*context_dim, dropout=0.1, max_len=24)

        # ConcatSquashLinear: 动态门控和偏置的线性层
        # 输入: context(1, 259) + x(20, 2) -> 输出(20, 512)
        self.concat1 = ConcatSquashLinear(2, 2*context_dim, context_dim+3)

        # Transformer 编码器层
        self.layer = nn.TransformerEncoderLayer(d_model=2*context_dim, nhead=2, dim_feedforward=2*context_dim)
        self.transformer_encoder = nn.TransformerEncoder(self.layer, num_layers=tf_layer)

        # 三个 ConcatSquashLinear 用于解码
        self.concat3 = ConcatSquashLinear(2*context_dim, context_dim, context_dim+3)
        self.concat4 = ConcatSquashLinear(context_dim, context_dim//2, context_dim+3)
        self.linear = ConcatSquashLinear(context_dim//2, 2, context_dim+3)


    def forward(self, x, beta, context, mask):
        """
        标准前向传播（单样本）

        参数:
        x: (batch_size, 20, 2) - 当前轨迹
        beta: (batch_size, 1, 1) - 时间步的 beta 值
        context: (batch_size, 10, 6) - 原始历史轨迹上下文
        mask: attention mask

        返回:
        预测的噪声 (batch_size, 20, 2)
        """
        batch_size = x.size(0)

        # 调整 beta 维度: (B, 1, 1)
        beta = beta.view(batch_size, 1, 1)

        # 处理 mask
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))

        # 编码上下文
        context = self.encoder_context(context, mask)  # (B, 1, 256)

        # 构建时间嵌入: [beta, sin(beta), cos(beta)] -> (B, 1, 3)
        time_emb = torch.cat([beta, torch.sin(beta), torch.cos(beta)], dim=-1)

        # 拼接时间嵌入和上下文: (B, 1, 256+3) = (B, 1, 259)
        ctx_emb = torch.cat([time_emb, context], dim=-1)

        # 第一层：结合上下文和当前轨迹
        x = self.concat1(ctx_emb, x)  # (B, 20, 512)

        # 添加位置编码并通过 Transformer
        final_emb = x.permute(1, 0, 2)  # (20, B, 512) - Transformer 期望 (T, B, F)
        final_emb = self.pos_emb(final_emb)
        trans = self.transformer_encoder(final_emb).permute(1, 0, 2)  # (B, 20, 512)

        # 解码链
        trans = self.concat3(ctx_emb, trans)  # (B, 20, 256)
        trans = self.concat4(ctx_emb, trans)  # (B, 20, 128)
        return self.linear(ctx_emb, trans)     # (B, 20, 2) - 预测的噪声


    def generate_accelerate(self, x, beta, context, mask):
        """
        加速推理的前向传播（批量生成）

        用于高效生成多个预测轨迹。区别于 forward 的单样本处理：
        1. 使用 batch_generate 方法并行处理多个样本
        2. 可以批量生成 k_pred=10 个预测

        参数:
        x: (batch_size, 10, 20, 2) - 批量轨迹 (B, n_agents, t_f, d_f)
        beta: (batch_size, 1, 1) - 时间步
        context: (batch_size, 10, 6) - 历史轨迹
        mask: attention mask

        返回:
        批量预测的噪声
        """
        batch_size = x.size(0)

        beta = beta.view(beta.size(0), 1, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        context = self.encoder_context(context, mask)

        # 时间嵌入
        time_emb = torch.cat([beta, torch.sin(beta), torch.cos(beta)], dim=-1)  # (B, 1, 3)

        # 上下文扩展：复制给每个预测
        # ctx_emb: (B, 10, 1, 259) -> 每个agent有独立的上下文
        ctx_emb = torch.cat([time_emb, context], dim=-1).repeat(1, 10, 1).unsqueeze(2)

        # x: (B, 10, 20, 2) -> 展平为 (B*10, 20, 2)
        # batch_generate 内部处理维度变换
        x = self.concat1.batch_generate(ctx_emb, x).contiguous().view(-1, 20, 512)
        # x: (B*10, 20, 512)

        # 位置编码 + Transformer
        final_emb = x.permute(1, 0, 2)
        final_emb = self.pos_emb(final_emb)
        trans = self.transformer_encoder(final_emb).permute(1, 0, 2)
        # trans: (B*10, 20, 512)

        # 重塑回 (B, 10, 20, 512)
        trans = trans.contiguous().view(-1, 10, 20, 512)

        # 解码链（批量版本）
        trans = self.concat3.batch_generate(ctx_emb, trans)
        trans = self.concat4.batch_generate(ctx_emb, trans)
        return self.linear.batch_generate(ctx_emb, trans)
