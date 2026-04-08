"""
网络层模块 (Model Layers)

包含 LED 模型中使用的各种神经网络层：
1. PositionalEncoding - Transformer 位置编码
2. ConcatSquashLinear - 动态门控线性层
3. GAT - 图注意力网络层
4. MLP - 多层感知机
5. social_transformer - 社会编码器
6. st_encoder - 时空编码器

作者: LED Team, CVPR 2023
"""

import math
import torch
import torch.nn as nn
from torch.nn import Module, Linear


# =============================================================================
# 1. 位置编码 (Positional Encoding)
# =============================================================================

class PositionalEncoding(nn.Module):
    """
    位置编码 (Positional Encoding)

    功能：为 Transformer 提供时序位置信息
    使用 sin/cos 的固定位置编码，与 BERT 等模型中的实现相同

    公式:
    PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
    PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
    """

    def __init__(self, d_model, dropout=0.1, max_len=5000):
        """
        参数:
        d_model: 模型维度
        dropout: dropout 概率
        max_len: 最大序列长度
        """
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # 创建位置编码矩阵: (max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)  # (max_len, 1)

        # 计算除数项
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )  # (d_model/2,)

        # 偶数维度用 sin，奇数维度用 cos
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        # 添加 batch 维度并转置: (max_len, d_model) -> (1, max_len, d_model) -> (max_len, 1, d_model)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer("pe", pe)  # 注册为 buffer（不参与梯度计算但会保存）

    def forward(self, x):
        """
        输入: x (seq_len, batch, d_model)
        输出: x + positional_encoding, 应用 dropout
        """
        x = x + self.pe[: x.size(0), :]
        return self.dropout(x)


# =============================================================================
# 2. 动态门控线性层 (Concat Squash Linear)
# =============================================================================

class ConcatSquashLinear(Module):
    """
    动态门控线性层 (Concat-Squash-Linear)

    核心思想：将上下文信息作为"动态偏置"和"动态门控"来调节线性变换

    公式: y = W·x * sigmoid(G·ctx) + B·ctx

    其中:
    - W, B, G 是可学习参数
    - ctx 是上下文向量（如时间嵌入）
    - x 是输入

    这种设计让网络能够根据当前状态（如扩散时间步）动态调整输出
    """

    def __init__(self, dim_in, dim_out, dim_ctx):
        """
        参数:
        dim_in: 输入维度
        dim_out: 输出维度
        dim_ctx: 上下文维度（如 time_emb 的维度）
        """
        super(ConcatSquashLinear, self).__init__()

        # 标准线性变换: dim_in -> dim_out
        self._layer = Linear(dim_in, dim_out)

        # 上下文到输出的偏置线性变换（无偏置）
        self._hyper_bias = Linear(dim_ctx, dim_out, bias=False)

        # 上下文到输出的门控线性变换
        self._hyper_gate = Linear(dim_ctx, dim_out)

    def forward(self, ctx, x):
        """
        标准前向传播（单样本）

        参数:
        ctx: (batch, 1, dim_ctx) - 上下文（时间嵌入等）
        x: (batch, seq_len, dim_in) - 输入特征

        返回:
        y: (batch, seq_len, dim_out) - 输出特征
        """
        # ctx: (B, 1, F_ctx), x: (B, T, F_in)
        gate = torch.sigmoid(self._hyper_gate(ctx))  # (B, 1, F_out) - 动态门控
        bias = self._hyper_bias(ctx)                  # (B, 1, F_out) - 动态偏置

        # y = W·x * gate + bias
        ret = self._layer(x) * gate + bias
        return ret

    def batch_generate(self, ctx, x):
        """
        批量生成的前向传播

        用于加速推理：并行处理多个agent的预测

        参数:
        ctx: (batch, n, 1, dim_ctx) - n 个上下文（如 n 个agent）
        x: (batch, n, seq_len, dim_in) - n 个输入序列

        返回:
        y: (batch, n, seq_len, dim_out) - n 个输出序列
        """
        # ctx: (B, n, 1, F_ctx), x: (B, n, T, F_in)
        gate = torch.sigmoid(self._hyper_gate(ctx))  # (B, n, 1, F_out)
        bias = self._hyper_bias(ctx)                  # (B, n, 1, F_out)

        # y = W·x * gate + bias
        ret = self._layer(x) * gate + bias
        return ret


# =============================================================================
# 3. 图注意力网络层 (Graph Attention Network)
# =============================================================================

class GAT(nn.Module):
    """
    图注意力网络层 (Graph Attention Network Layer)

    功能：在图结构数据上进行注意力机制的聚合操作
    用于建模场景中不同 agent 之间的社交交互

    注意力公式:
    Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
    """
    # 注意：实际代码中 st_encoder 和 social_transformer 直接使用了其他定义
    # 这里的 GAT 类定义了标准的 GAT 层结构，但可能未在主代码中使用

    def __init__(self, in_feat=2, out_feat=64, n_head=4, dropout=0.1, skip=True):
        """
        参数:
        in_feat: 输入特征维度
        out_feat: 输出特征维度
        n_head: 注意力头数
        dropout: dropout 概率
        skip: 是否使用残差连接
        """
        super(GAT, self).__init__()
        self.in_feat = in_feat
        self.out_feat = out_feat
        self.n_head = n_head
        self.skip = skip

        # 注意力参数
        self.w = nn.Parameter(torch.Tensor(n_head, in_feat, out_feat))       # (n_head, in_feat, out_feat)
        self.a_src = nn.Parameter(torch.Tensor(n_head, out_feat, 1))          # (n_head, out_feat, 1)
        self.a_dst = nn.Parameter(torch.Tensor(n_head, out_feat, 1))          # (n_head, out_feat, 1)
        self.bias = nn.Parameter(torch.Tensor(out_feat))

        self.leaky_relu = nn.LeakyReLU(negative_slope=0.2)
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

        # Xavier 初始化
        nn.init.xavier_uniform_(self.w, gain=1.414)
        nn.init.xavier_uniform_(self.a_src, gain=1.414)
        nn.init.xavier_uniform_(self.a_dst, gain=1.414)
        nn.init.constant_(self.bias, 0)

    def forward(self, h, mask):
        """
        输入:
        h: (batch, num_nodes, in_feat) - 节点特征
        mask: (batch, num_nodes, num_nodes) - 邻接矩阵掩码

        返回:
        out: (batch, num_nodes, out_feat) - 更新后的节点特征
        attn: (batch, n_head, num_nodes, num_nodes) - 注意力权重
        """
        # 线性变换: (B, N, in_feat) -> (B, N, n_head, out_feat)
        h_prime = h.unsqueeze(1) @ self.w  # (B, n_head, N, out_feat)

        # 计算注意力分数
        attn_src = h_prime @ self.a_src  # (B, n_head, N, 1)
        attn_dst = h_prime @ self.a_dst  # (B, n_head, N, 1)
        attn = attn_src @ attn_dst.permute(0, 1, 3, 2)  # (B, n_head, N, N)

        # LeakyReLU + softmax
        attn = self.leaky_relu(attn)
        attn = self.softmax(attn)
        attn = self.dropout(attn)

        # 应用注意力权重
        attn = attn * mask if mask is not None else attn
        out = (attn @ h_prime).sum(dim=1) + self.bias  # (B, N, out_feat)

        if self.skip:
            out += h_prime.sum(dim=1)  # 残差连接

        return out, attn


# =============================================================================
# 4. 多层感知机 (MLP)
# =============================================================================

class MLP(nn.Module):
    """
    多层感知机 (Multi-Layer Perceptron)

    功能：简单的全连接网络

    结构：[input, hidden1, hidden2, ..., output]
    每层之间有激活函数，最后一层可选 dropout
    """

    def __init__(self, in_feat, out_feat, hid_feat=(1024, 512), activation=None, dropout=-1):
        """
        参数:
        in_feat: 输入维度
        out_feat: 输出维度
        hid_feat: 隐藏层维度元组，如 (1024, 512) 表示两层隐藏层
        activation: 激活函数（默认恒等映射）
        dropout: dropout 概率（-1 表示不使用）
        """
        super(MLP, self).__init__()

        # 构建所有层: (in_feat, hid1, hid2, ..., out_feat)
        dims = (in_feat, ) + hid_feat + (out_feat, )
        self.layers = nn.ModuleList()
        for i in range(len(dims) - 1):
            self.layers.append(nn.Linear(dims[i], dims[i + 1]))

        self.activation = activation if activation is not None else lambda x: x
        self.dropout = nn.Dropout(dropout) if dropout != -1 else lambda x: x

    def forward(self, x):
        """
        输入: x (batch, in_feat)
        输出: x (batch, out_feat)
        """
        for i in range(len(self.layers)):
            x = self.activation(x)  # 激活
            x = self.dropout(x)      # Dropout
            x = self.layers[i](x)    # 线性变换
        return x


# =============================================================================
# 5. 社会 Transformer 编码器
# =============================================================================

class social_transformer(nn.Module):
    """
    社会 Transformer 编码器

    功能：编码场景中所有 agent 的历史轨迹，捕捉社交交互信息

    与 model_diffusion.py 中的 st_encoder 不同，这里使用 Transformer 而非 GRU

    输入: (batch_size, t_h, d_h) - 历史轨迹
    输出: (batch_size, 1, 256) - 编码后的社交特征
    """
    # 注意：在 model_diffusion.py 中 st_encoder 被导入并使用
    # 这里单独定义了一个更简单的版本

    def __init__(self, past_len):
        """
        参数:
        past_len: 历史轨迹的帧数
        """
        super(social_transformer, self).__init__()

        # 将展平的历史轨迹映射到 256 维
        self.encode_past = nn.Linear(past_len * 6, 256, bias=False)

        # Transformer 编码器
        self.layer = nn.TransformerEncoderLayer(d_model=256, nhead=2, dim_feedforward=256)
        self.transformer_encoder = nn.TransformerEncoder(self.layer, num_layers=2)

    def forward(self, h, mask):
        """
        输入:
        h: (batch_size, t_h, 2) - 历史轨迹
        mask: attention mask

        输出:
        h_feat: (batch_size, 1, 256) - 编码后的特征
        """
        # 展平 + 线性映射: (B, t_h, 2) -> (B, t_h*2) -> (B, 256) -> (B, 1, 256)
        h_feat = self.encode_past(h.reshape(h.size(0), -1)).unsqueeze(1)

        # Transformer 编码
        h_feat_ = self.transformer_encoder(h_feat, mask)

        # 残差连接
        h_feat = h_feat + h_feat_

        return h_feat


# =============================================================================
# 6. 时空编码器
# =============================================================================

class st_encoder(nn.Module):
    """
    时空编码器 (Spatio-Temporal Encoder)

    功能：将轨迹序列编码为固定维度特征向量

    结构：
    1. Conv1d: 空间卷积（卷积核 3，步长 1，padding 1）
    2. GRU: 时序聚合

    与 model_diffusion.py 中的 st_encoder 基本相同
    """
    # 注意：这个定义在 model_diffusion.py 中也被导入使用
    # 实际使用时以 model_diffusion.py 中的定义为准

    def __init__(self):
        super().__init__()
        channel_in = 6       # 输入通道：6维特征
        channel_out = 32     # 卷积输出
        dim_kernel = 3       # 卷积核大小
        self.dim_embedding_key = 256  # GRU 输出维度

        # 空间卷积：保留时间维度
        self.spatial_conv = nn.Conv1d(channel_in, channel_out, dim_kernel, stride=1, padding=1)
        # 时序编码：GRU
        self.temporal_encoder = nn.GRU(channel_out, self.dim_embedding_key, 1, batch_first=True)

        self.relu = nn.ReLU()

        self.reset_parameters()

    def reset_parameters(self):
        """Kaiming 正态初始化"""
        nn.init.kaiming_normal_(self.spatial_conv.weight)
        nn.init.kaiming_normal_(self.temporal_encoder.weight_ih_l0)
        nn.init.kaiming_normal_(self.temporal_encoder.weight_hh_l0)
        nn.init.zeros_(self.spatial_conv.bias)
        nn.init.zeros_(self.temporal_encoder.bias_ih_l0)
        nn.init.zeros_(self.temporal_encoder.bias_hh_l0)

    def forward(self, X):
        """
        输入: X (b, T, 2) - b 个轨迹，每个 T 帧，每帧 2 坐标
        输出: (b, 256) - b 个特征向量
        """
        # 转换维度: (b, 2, T)
        X_t = torch.transpose(X, 1, 2)

        # 空间卷积: (b, 32, T)
        X_after_spatial = self.relu(self.spatial_conv(X_t))

        # 转回: (b, T, 32)
        X_embed = torch.transpose(X_after_spatial, 1, 2)

        # GRU 编码，取最后隐状态
        output_x, state_x = self.temporal_encoder(X_embed)
        state_x = state_x.squeeze(0)  # (b, 256)

        return state_x
