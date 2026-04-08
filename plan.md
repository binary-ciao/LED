---
name: LED 项目工作计划
created: 2026-04-08
updated: 2026-04-08
---

# LED 项目工作计划

## 项目目标
实现和实验 LED 扩散模型用于随机轨迹预测

## 工作阶段
- [ ] 阶段一：环境配置与数据准备
- [ ] 阶段二：模型训练与调试
- [ ] 阶段三：评估与结果分析

## 阶段一：环境配置与数据准备

### 待办事项
- [x] 下载 NBA 数据集和预训练模型（Google Drive）- 数据已就绪
- [ ] 安装 PyTorch（Mac 环境：CPU 或 MPS 版本）
- [ ] 安装其他依赖: `pip install -r requirements.txt`

### 资源链接
- 数据和模型: https://drive.google.com/drive/folders/1Uy8-WvlCp7n3zJKiEX0uONlEcx2u3Nnx
- 预训练核心去噪模型: `results/checkpoints/base_diffusion_model.p`

## 阶段二：模型训练与调试

### 待办事项
- [ ] 运行训练测试 `python main_led_nba.py --cfg led_augment --gpu 0 --train 1 --info test`
- [ ] 验证 loss 收敛
- [ ] 调试数据加载

### 关键配置 (cfg/nba/led_augment.yml)
- past_frames: 10, future_frames: 20
- train_batch_size: 10, num_epochs: 100
- diffusion steps: 100

## 阶段三：评估与结果分析

### 待办事项
- [ ] 加载预训练模型进行评估
- [ ] 计算 ADE/FDE 指标
- [ ] 可视化预测结果

### 预期结果（论文报告）
- ADE(4s): 0.8095, FDE(4s): 1.0960
- NBA 推理速度提升 19.3 倍

## 当前状态
- **环境**: work-04 (Python 3.10.0)
- **PyTorch**: 未安装
- **数据**: ✅ 已就绪 (data/files/)
- **下一步**: 安装 PyTorch 和依赖
