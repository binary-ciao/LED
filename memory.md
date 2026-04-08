# 项目记忆

## 项目概述
- **项目名**：LED (Leapfrog Diffusion Model)
- **论文**：CVPR 2023 - "Leapfrog Diffusion Model for Stochastic Trajectory Prediction"
- **任务**：随机轨迹预测（多模态未来轨迹生成）
- **数据集**：NBA（当前）、支持 ETH-UCY/SDD/NFL

## 技术架构

### 核心组件
| 组件 | 文件 | 说明 |
|------|------|------|
| 跳跃初始化器 | `models/model_led_initializer.py` | 核心创新，直接学习多模态分布 |
| 核心去噪模型 | `models/model_diffusion.py` | Transformer Denoising Model |
| 训练器 | `trainer/train_led_trajectory_augment_input.py` | 训练流程和加速推理 |
| 网络层 | `models/layers.py` | PositionalEncoding, ConcatSquashLinear, GAT, MLP |

### 模型参数
- **LEDInitializer**: 4,634,721 参数（可训练）
- **CoreDenoisingModel**: 6,568,720 参数（预训练）
- **输入**: 历史轨迹（10帧, 6维: 绝对位置+相对位置+速度）
- **输出**: 未来轨迹 (20帧, 2维坐标) × 20 个预测样本

### 扩散配置
- 扩散步数: 100
- beta: 0.0001 → 0.05 (linear schedule)
- 推理加速: 仅需 5 步去噪（而非 100 步）

### 损失函数
- `loss_dist`: 预测轨迹与真实轨迹的 L2 距离（时间加权）
- `loss_uncertainty`: 不确定性损失（方差正则化）
- `loss = loss_dist * 50 + loss_uncertainty`

## 数据与配置
- **配置文件**: `cfg/nba/led_augment.yml`
- **轨迹归一化**: mean=[14, 7.5], scale=5
- **训练批量**: 10, 测试批量: 500
- **学习率**: 0.001, decay_step=8, decay_gamma=0.5

## 当前环境状态
- **Python**: 3.10.0
- **Conda 环境**: work-04
- **PyTorch**: ❌ 未安装
- **CUDA**: Mac 环境，无 NVIDIA CUDA

## 待办
- [ ] 安装 PyTorch (Mac 可用 MPS 或 CPU)
- [ ] 下载数据和预训练模型
- [ ] 验证训练流程

## 关键代码位置
- 数据预处理: `train_led_trajectory_augment_input.py:258-282` (data_preprocess)
- 训练循环: `train_led_trajectory_augment_input.py:238-255` (fit)
- 加速推理: `train_led_trajectory_augment_input.py:217-234` (p_sample_loop_accelerate)
- 单模型测试: `train_led_trajectory_augment_input.py:402-441` (test_single_model)
