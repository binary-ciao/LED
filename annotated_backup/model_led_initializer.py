"""
跳跃初始化器 (LED Initializer) - LED 模型的核心创新

传统扩散模型需要从纯噪声开始，经过大量去噪步骤（通常 100+ 步）才能生成有意义的预测。
跳跃初始化器的核心思想是：训练一个神经网络，直接学习未来轨迹的多模态分布，
从而将初始状态"跳跃"到接近目标分布的位置，大幅减少去噪步骤（仅需 5 步）。

该网络预测：
1. mean_estimation: 未来轨迹的均值（每个时间步的坐标）
2. variance_estimation: 预测的不确定性/方差（反映场景复杂度）
3. sample_prediction: 基于方差采样的预测轨迹

作者: LED Team, CVPR 2023
"""

import torch
import torch.nn as nn
from models.layers import MLP, social_transformer, st_encoder


class LEDInitializer(nn.Module):
    """
    跳跃初始化器网络

    功能：给定历史轨迹，直接输出未来轨迹的初始采样分布参数
    （均值、方差、缩放因子），用于初始化扩散模型的起点

    参数说明:
    ----
    t_h: int = 8, 历史轨迹的时间步数（默认 8 帧）
    d_h: int = 6, 每帧的特征维度（默认 6: 绝对x + 绝对y + 相对x + 相对y + 速度x + 速度y）
    t_f: int = 40, 未来轨迹的时间步数（默认 40 帧，NBA 是 20）
    d_f: int = 2, 未来坐标维度（x, y）
    k_pred: int = 20, 预测的样本数量（多模态预测的数量）
    """

    def __init__(self, t_h: int=8, d_h: int=6, t_f: int=40, d_f: int=2, k_pred: int=20):
        super(LEDInitializer, self).__init__()
        # 预测样本数量（每个输入生成 k_pred 个不同的预测）
        self.n = k_pred
        # 输入维度 = 历史帧数 × 特征维度
        self.input_dim = t_h * d_h
        # 输出维度 = 未来帧数 × 坐标维度 × 预测样本数
        self.output_dim = t_f * d_f * k_pred
        # 未来轨迹长度（时间步数）
        self.fut_len = t_f

        # ---------- 四个编码器分支 ----------
        # 1. 社会编码器：编码周围agent的影响（Transformer + 社交注意力）
        self.social_encoder = social_transformer(t_h)

        # 2. 自身方差编码器：估计预测的不确定性
        self.ego_var_encoder = st_encoder()

        # 3. 自身均值编码器：估计未来轨迹的均值
        self.ego_mean_encoder = st_encoder()

        # 4. 自身尺度编码器：估计全局缩放因子
        self.ego_scale_encoder = st_encoder()

        # 尺度特征提取：从 scale 预测值提取更有表达力的特征
        self.scale_encoder = MLP(1, 32, hid_feat=(4, 16), activation=nn.ReLU())

        # ---------- 三个解码器 ----------
        # 方差解码器：输入 = ego_var_embed(256) + social_embed(256) + scale_feat(32) = 544
        # 输出 = t_f × d_f × k_pred = 未来轨迹的方差
        self.var_decoder = MLP(256*2+32, self.output_dim, hid_feat=(1024, 1024), activation=nn.ReLU())

        # 均值解码器：输入 = ego_mean_embed(256) + social_embed(256) = 512
        # 输出 = t_f × d_f = 未来轨迹的均值
        self.mean_decoder = MLP(256*2, t_f * d_f, hid_feat=(256, 128), activation=nn.ReLU())

        # 尺度解码器：输入 = ego_scale_embed(256) + social_embed(256) = 512
        # 输出 = 1, 全局缩放因子
        self.scale_decoder = MLP(256*2, 1, hid_feat=(256, 128), activation=nn.ReLU())


    def forward(self, x, mask=None):
        """
        前向传播

        输入:
        ----
        x: torch.Tensor, 历史轨迹，形状为 (batch_size, t_h, d_h)
           例如 NBA: (batch_size, 10, 6) = (batch_size, 10帧, 6维特征)
        mask: torch.Tensor, 社交掩码，形状为 (batch_size, batch_size)
              用于区分不同场景中的不同agent

        输出:
        ----
        guess_var: torch.Tensor, 采样方差 (batch_size, k_pred, t_f, d_f)
                   形状例如: (32, 20, 20, 2) = 32个样本, 20个预测, 20帧, 2坐标
        guess_mean: torch.Tensor, 预测均值 (batch_size, t_f, d_f)
                    形状例如: (32, 20, 2) = 32个样本, 20帧, 2坐标
        guess_scale: torch.Tensor, 缩放因子 (batch_size, 1)
                     标量，用于调节采样分布的尺度
        """
        # 处理 mask：0 -> -inf（掩蔽）, 1 -> 0（保留）
        # 这样 transformer 的 attention 可以正确处理被掩蔽的位置
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))

        # 通过社会编码器获取社交嵌入
        social_embed = self.social_encoder(x, mask)  # (B, 1, 256)
        social_embed = social_embed.squeeze(1)         # (B, 256)

        # 通过三个自身编码器获取各自的嵌入
        ego_var_embed = self.ego_var_encoder(x)   # (B, 256)
        ego_mean_embed = self.ego_mean_encoder(x) # (B, 256)
        ego_scale_embed = self.ego_scale_encoder(x) # (B, 256)

        # ---------- 均值预测 ----------
        # 融合自身均值信息和社会信息
        mean_total = torch.cat((ego_mean_embed, social_embed), dim=-1)  # (B, 512)
        # 解码为未来轨迹均值，reshape 为 (B, t_f, d_f)
        guess_mean = self.mean_decoder(mean_total).contiguous().view(-1, self.fut_len, 2)

        # ---------- 尺度预测 ----------
        scale_total = torch.cat((ego_scale_embed, social_embed), dim=-1)  # (B, 512)
        guess_scale = self.scale_decoder(scale_total)  # (B, 1)

        # 将尺度转换为特征表示
        guess_scale_feat = self.scale_encoder(guess_scale)  # (B, 32)

        # ---------- 方差预测 ----------
        # 方差融合了：ego_var + social + scale_feat
        var_total = torch.cat((ego_var_embed, social_embed, guess_scale_feat), dim=-1)  # (B, 544)
        # 输出形状: (B, k_pred, t_f, d_f) = (B, 20, 20, 2)
        guess_var = self.var_decoder(var_total).reshape(x.size(0), self.n, self.fut_len, 2)

        return guess_var, guess_mean, guess_scale
