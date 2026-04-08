"""
LED 训练器

训练流程和加速推理实现

核心流程：
1. 数据加载与预处理
2. 跳跃初始化器训练
3. 扩散模型加速推理（仅需5步）

作者: LED Team, CVPR 2023
"""

import os
import time
import torch
import random
import numpy as np
import torch.nn as nn

from utils.config import Config
from utils.utils import print_log

from torch.utils.data import DataLoader
from data.dataloader_nba import NBADataset, seq_collate

from models.model_led_initializer import LEDInitializer as InitializationModel
from models.model_diffusion import TransformerDenoisingModel as CoreDenoisingModel

import pdb

# ============================================================================
# 常量定义
# ============================================================================

# 加速推理使用的去噪步数（而非完整的 100 步）
# 这是 LED 的核心创新：跳跃初始化 + 少量去噪步 = 高质量预测
NUM_Tau = 5


# ============================================================================
# Trainer 类
# ============================================================================

class Trainer:
    """
    LED 模型训练器

    功能：
    1. 加载 NBA 数据集
    2. 管理扩散模型的参数和配置
    3. 训练跳跃初始化器
    4. 提供加速推理接口

    使用方式：
    trainer = Trainer(config)
    trainer.fit()  # 训练
    trainer.test_single_model()  # 测试
    """

    def __init__(self, config):
        """
        初始化训练器

        参数:
        config: 命令行参数，包含 cuda, gpu, learning_rate, max_epochs, cfg, info 等
        """
        # 设置 CUDA 设备
        if torch.cuda.is_available():
            torch.cuda.set_device(config.gpu)

        # 确定设备：cuda 或 cpu
        # 注意：Mac 可以使用 MPS，但当前代码未支持
        self.device = torch.device('cuda') if config.cuda else torch.device('cpu')

        # 加载配置文件 (cfg/nba/led_augment.yml)
        self.cfg = Config(config.cfg, config.info)

        # ------------------------- 数据加载器 -------------------------
        train_dset = NBADataset(
            obs_len=self.cfg.past_frames,   # 10 帧历史
            pred_len=self.cfg.future_frames, # 20 帧未来
            training=True)

        self.train_loader = DataLoader(
            train_dset,
            batch_size=self.cfg.train_batch_size,  # 10
            shuffle=True,
            num_workers=4,
            collate_fn=seq_collate,
            pin_memory=True)

        test_dset = NBADataset(
            obs_len=self.cfg.past_frames,
            pred_len=self.cfg.future_frames,
            training=False)

        self.test_loader = DataLoader(
            test_dset,
            batch_size=self.cfg.test_batch_size,  # 500
            shuffle=False,
            num_workers=4,
            collate_fn=seq_collate,
            pin_memory=True)

        # ------------------------- 数据归一化参数 -------------------------
        # 轨迹均值和缩放因子用于归一化
        self.traj_mean = torch.FloatTensor(self.cfg.traj_mean).cuda().unsqueeze(0).unsqueeze(0).unsqueeze(0)
        self.traj_scale = self.cfg.traj_scale  # 5

        # ------------------------- 扩散模型参数 -------------------------
        # 总扩散步数（论文中使用 100 步）
        self.n_steps = self.cfg.diffusion.steps

        # 生成 beta 调度表（线性 schedule）
        self.betas = self.make_beta_schedule(
            schedule=self.cfg.diffusion.beta_schedule,
            n_timesteps=self.n_steps,
            start=self.cfg.diffusion.beta_start,  # 1e-4
            end=self.cfg.diffusion.beta_end        # 5e-2
        ).cuda()

        # 计算扩散过程的累积参数
        self.alphas = 1 - self.betas
        self.alphas_prod = torch.cumprod(self.alphas, 0)           # \bar{\alpha}_t
        self.alphas_bar_sqrt = torch.sqrt(self.alphas_prod)
        self.one_minus_alphas_bar_sqrt = torch.sqrt(1 - self.alphas_prod)

        # ------------------------- 模型定义 -------------------------
        # 核心去噪模型（预训练，固定）
        self.model = CoreDenoisingModel().cuda()
        model_cp = torch.load(self.cfg.pretrained_core_denoising_model, map_location='cpu')
        self.model.load_state_dict(model_cp['model_dict'])

        # 跳跃初始化器（需要训练）
        self.model_initializer = InitializationModel(
            t_h=10, d_h=6, t_f=20, d_f=2, k_pred=20).cuda()

        # 优化器和学习率调度器
        self.opt = torch.optim.AdamW(
            self.model_initializer.parameters(),
            lr=config.learning_rate)  # 0.002
        self.scheduler_model = torch.optim.lr_scheduler.StepLR(
            self.opt,
            step_size=self.cfg.decay_step,   # 8
            gamma=self.cfg.decay_gamma)      # 0.5

        # ------------------------- 日志 -------------------------
        self.log = open(os.path.join(self.cfg.log_dir, 'log.txt'), 'a+')
        self.print_model_param(self.model, name='Core Denoising Model')
        self.print_model_param(self.model_initializer, name='Initialization Model')

        # 时间加权因子：近期时间步权重更高
        # [20, 19, 18, ..., 1] / 10，归一化
        self.temporal_reweight = torch.FloatTensor(
            [21 - i for i in range(1, 21)]).cuda().unsqueeze(0).unsqueeze(0) / 10


    def print_model_param(self, model: nn.Module, name: str = 'Model') -> None:
        """
        打印模型的参数量

        参数:
        model: PyTorch 模型
        name: 模型名称（用于日志）
        """
        total_num = sum(p.numel() for p in model.parameters())
        trainable_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print_log(f"[{name}] Trainable/Total: {trainable_num}/{total_num}", self.log)
        return None


    def make_beta_schedule(self, schedule: str = 'linear',
            n_timesteps: int = 1000,
            start: float = 1e-5, end: float = 1e-2) -> torch.Tensor:
        """
        生成 beta 调度表

        beta 控制每一步添加到数据的噪声量

        参数:
        schedule: 调度类型 ['linear', 'quad', 'sigmoid']
        n_timesteps: 扩散步数
        start: beta 起始值
        end: beta 结束值

        返回:
        betas: Tensor, 形状 (n_timesteps)
        """
        if schedule == 'linear':
            # 线性调度：从 start 线性增长到 end
            betas = torch.linspace(start, end, n_timesteps)
        elif schedule == "quad":
            # 二次调度
            betas = torch.linspace(start ** 0.5, end ** 0.5, n_timesteps) ** 2
        elif schedule == "sigmoid":
            # Sigmoid 调度：中间陡峭，两端平缓
            betas = torch.linspace(-6, 6, n_timesteps)
            betas = torch.sigmoid(betas) * (end - start) + start
        return betas


    def extract(self, input, t, x):
        """
        根据时间步 t 从 input 中提取对应值

        用于获取特定扩散步的 alpha, beta 等参数

        参数:
        input: 预计算的参数表（如 alphas_bar_sqrt）
        t: 时间步索引
        x: 用于获取输出形状

        返回:
        提取后的参数，reshape 为与 x 兼容的形状
        """
        shape = x.shape
        out = torch.gather(input, 0, t.to(input.device))
        reshape = [t.shape[0]] + [1] * (len(shape) - 1)
        return out.reshape(*reshape)


    def noise_estimation_loss(self, x, y_0, mask):
        """
        噪声估计损失（DDPM 的标准损失）

        给定带噪声的 y 和真实 y_0，预测噪声 e_theta

        注意：这个方法在当前代码中未被使用，
        实际使用的是 p_sample_loop_accelerate 方式的损失
        """
        batch_size = x.shape[0]

        # 随机采样时间步（每对样本使用不同的时间步）
        t = torch.randint(0, self.n_steps, size=(batch_size // 2 + 1,)).to(x.device)
        t = torch.cat([t, self.n_steps - t - 1], dim=0)[:batch_size]

        # 计算噪声目标
        a = self.extract(self.alphas_bar_sqrt, t, y_0)      # x0 的系数
        beta = self.extract(self.betas, t, y_0)              # beta 值
        am1 = self.extract(self.one_minus_alphas_bar_sqrt, t, y_0)  # noise 的系数

        e = torch.randn_like(y_0)  # 真实噪声

        # 加噪：y = a * y_0 + am1 * e
        y = y_0 * a + e * am1

        # 预测噪声
        output = self.model(y, beta, x, mask)

        # MSE 损失
        return (e - output).square().mean()


    def p_sample(self, x, mask, cur_y, t):
        """
        单步去噪采样（标准 DDPM）

        参数:
        x: 历史轨迹上下文 (batch, 10, 6)
        mask: attention mask
        cur_y: 当前带噪声的轨迹 (batch, 20, 2)
        t: 当前时间步（0 = 最后一步）

        返回:
        去噪后的轨迹
        """
        if t == 0:
            # 最后一步：无噪声
            z = torch.zeros_like(cur_y).to(x.device)
        else:
            z = torch.randn_like(cur_y).to(x.device)

        t = torch.tensor([t]).cuda()

        # 噪声预测因子
        eps_factor = ((1 - self.extract(self.alphas, t, cur_y)) /
                      self.extract(self.one_minus_alphas_bar_sqrt, t, cur_y))

        # 预测噪声
        beta = self.extract(self.betas, t.repeat(x.shape[0]), cur_y)
        eps_theta = self.model(cur_y, beta, x, mask)

        # 计算均值
        mean = (1 / self.extract(self.alphas, t, cur_y).sqrt()) * (cur_y - (eps_factor * eps_theta))

        # 添加噪声
        sigma_t = self.extract(self.betas, t, cur_y).sqrt()
        sample = mean + sigma_t * z

        return sample


    def p_sample_accelerate(self, x, mask, cur_y, t):
        """
        加速版单步去噪采样

        与 p_sample 的区别：
        1. 使用 generate_accelerate 进行批量处理
        2. 最后一步的噪声缩放到极小值 (0.00001)
        """
        if t == 0:
            z = torch.zeros_like(cur_y).to(x.device)
        else:
            z = torch.randn_like(cur_y).to(x.device)

        t = torch.tensor([t]).cuda()

        eps_factor = ((1 - self.extract(self.alphas, t, cur_y)) /
                      self.extract(self.one_minus_alphas_bar_sqrt, t, cur_y))

        beta = self.extract(self.betas, t.repeat(x.shape[0]), cur_y)
        eps_theta = self.model.generate_accelerate(cur_y, beta, x, mask)

        mean = (1 / self.extract(self.alphas, t, cur_y).sqrt()) * (cur_y - (eps_factor * eps_theta))

        z = torch.randn_like(cur_y).to(x.device)
        sigma_t = self.extract(self.betas, t, cur_y).sqrt()

        # 关键：最后一步的噪声几乎为零
        sample = mean + sigma_t * z * 0.00001

        return sample


    def p_sample_loop(self, x, mask, shape):
        """
        标准去噪循环（完整 100 步，用于对比）

        参数:
        x: 历史轨迹
        mask: attention mask
        shape: 输出形状

        返回:
        20 个预测轨迹样本
        """
        self.model.eval()
        prediction_total = torch.Tensor().cuda()

        for _ in range(20):  # 生成 20 个预测
            # 从纯噪声开始
            cur_y = torch.randn(shape).to(x.device)
            # 完整 100 步去噪
            for i in reversed(range(self.n_steps)):
                cur_y = self.p_sample(x, mask, cur_y, i)
            prediction_total = torch.cat((prediction_total, cur_y.unsqueeze(1)), dim=1)

        return prediction_total


    def p_sample_loop_mean(self, x, mask, loc):
        """
        从给定初始位置开始的去噪循环（用于生成均值轨迹）

        参数:
        x: 历史轨迹
        mask: attention mask
        loc: 初始位置（来自 initializer 的均值预测）

        返回:
        去噪后的轨迹
        """
        prediction_total = torch.Tensor().cuda()
        for loc_i in range(1):
            cur_y = loc
            for i in reversed(range(NUM_Tau)):
                cur_y = self.p_sample(x, mask, cur_y, i)
            prediction_total = torch.cat((prediction_total, cur_y.unsqueeze(1)), dim=1)
        return prediction_total


    def p_sample_loop_accelerate(self, x, mask, loc):
        """
        加速去噪循环（核心创新！）

        仅需 5 步去噪即可获得高质量预测

        参数:
        x: 历史轨迹 (batch, 10, 6)
        mask: attention mask (batch, batch)
        loc: 初始化器输出的初始位置 (batch, 20, 20, 2)
             loc = sample_prediction + mean_estimation

        返回:
        prediction_total: (batch, 20, 20, 2) - 20个agent，每个20个预测轨迹
        """
        prediction_total = torch.Tensor().cuda()

        # 分两部分处理（代码逻辑）
        cur_y = loc[:, :10]   # 前 10 个 agent
        for i in reversed(range(NUM_Tau)):
            cur_y = self.p_sample_accelerate(x, mask, cur_y, i)

        cur_y_ = loc[:, 10:]  # 后 10 个 agent
        for i in reversed(range(NUM_Tau)):
            cur_y_ = self.p_sample_accelerate(x, mask, cur_y_, i)

        # 合并：形状 (batch, 20, 20, 2)
        prediction_total = torch.cat((cur_y_, cur_y), dim=1)
        return prediction_total


    def fit(self):
        """
        训练循环
        """
        for epoch in range(0, self.cfg.num_epochs):
            # 单轮训练
            loss_total, loss_distance, loss_uncertainty = self._train_single_epoch(epoch)

            # 打印日志
            print_log(
                f'[{time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())}] '
                f'Epoch: {epoch}\t\tLoss: {loss_total:.6f}\t'
                f'Loss Dist.: {loss_distance:.6f}\t'
                f'Loss Uncertainty: {loss_uncertainty:.6f}',
                self.log)

            # 定期测试
            if (epoch + 1) % self.cfg.test_interval == 0:
                performance, samples = self._test_single_epoch()
                for time_i in range(4):
                    print_log(
                        f'--ADE({time_i+1}s): {performance["ADE"][time_i]/samples:.4f}\t'
                        f'--FDE({time_i+1}s): {performance["FDE"][time_i]/samples:.4f}',
                        self.log)

                # 保存模型
                cp_path = self.cfg.model_path % (epoch + 1)
                model_cp = {'model_initializer_dict': self.model_initializer.state_dict()}
                torch.save(model_cp, cp_path)

            # 学习率衰减
            self.scheduler_model.step()


    def data_preprocess(self, data):
        """
        数据预处理

        输入数据结构 (from NBADataset):
        - pre_motion_3D: (batch, 11, 10, 2) - 历史轨迹
        - fut_motion_3D: (batch, 11, 20, 2) - 未来轨迹
        - pre_motion_mask: (batch, 11, 10) - 历史掩码
        - fut_motion_mask: (batch, 11, 20) - 未来掩码

        其中 batch 内每个样本是同一场比赛的 11 个球员

        处理后:
        - past_traj: (batch*11, 10, 6) - 拼接的绝对/相对/速度轨迹
        - fut_traj: (batch*11, 20, 2) - 未来轨迹
        - traj_mask: (batch*11, batch*11) - 社交掩码
        """
        batch_size = data['pre_motion_3D'].shape[0]  # batch 大小

        # 构建社交掩码：每个样本内部 11 个 agent 全连接
        # 但不同样本之间 agent 不交互
        traj_mask = torch.zeros(batch_size*11, batch_size*11).cuda()
        for i in range(batch_size):
            traj_mask[i*11:(i+1)*11, i*11:(i+1)*11] = 1.

        # 最后一帧的位置作为参考点
        initial_pos = data['pre_motion_3D'].cuda()[:, :, -1:]  # (batch, 11, 1, 2)

        # 归一化历史轨迹：绝对位置
        past_traj_abs = ((data['pre_motion_3D'].cuda() - self.traj_mean) /
                         self.traj_scale).contiguous().view(-1, 10, 2)

        # 归一化历史轨迹：相对位置（相对于最后一帧）
        past_traj_rel = ((data['pre_motion_3D'].cuda() - initial_pos) /
                         self.traj_scale).contiguous().view(-1, 10, 2)

        # 计算速度（相对位置的差分）
        past_traj_vel = torch.cat(
            (past_traj_rel[:, 1:] - past_traj_rel[:, :-1],
             torch.zeros_like(past_traj_rel[:, -1:])),
            dim=1)

        # 拼接三种特征：绝对 + 相对 + 速度
        past_traj = torch.cat((past_traj_abs, past_traj_rel, past_traj_vel), dim=-1)

        # 归一化未来轨迹
        fut_traj = ((data['fut_motion_3D'].cuda() - initial_pos) /
                    self.traj_scale).contiguous().view(-1, 20, 2)

        return batch_size, traj_mask, past_traj, fut_traj


    def _train_single_epoch(self, epoch):
        """
        单轮训练
        """
        self.model.train()
        self.model_initializer.train()

        loss_total, loss_dt, loss_dc, count = 0, 0, 0, 0

        for data in self.train_loader:
            # 数据预处理
            batch_size, traj_mask, past_traj, fut_traj = self.data_preprocess(data)

            # ========== 跳跃初始化器前向传播 ==========
            sample_prediction, mean_estimation, variance_estimation = self.model_initializer(
                past_traj, traj_mask)

            # 处理采样预测：
            # 1. 用方差调整采样分布
            # 2. 归一化确保数值稳定
            sample_prediction = (
                torch.exp(variance_estimation/2)[..., None, None] *
                sample_prediction /
                sample_prediction.std(dim=1).mean(dim=(1, 2))[:, None, None, None]
            )

            # 初始化位置 = 采样 + 均值
            loc = sample_prediction + mean_estimation[:, None]

            # ========== 加速去噪 ==========
            generated_y = self.p_sample_loop_accelerate(past_traj, traj_mask, loc)

            # ========== 计算损失 ==========
            # 距离损失：预测 vs 真实轨迹，按时间加权
            loss_dist = (
                (generated_y - fut_traj.unsqueeze(dim=1)).norm(p=2, dim=-1) *
                self.temporal_reweight
            ).mean(dim=-1).min(dim=1)[0].mean()

            # 不确定性损失：
            # - 第一项：exp(-variance) * 距离（鼓励对简单样本降低方差）
            # - 第二项：variance（正则化，防止方差过大）
            loss_uncertainty = (
                torch.exp(-variance_estimation) *
                (generated_y - fut_traj.unsqueeze(dim=1)).norm(p=2, dim=-1).mean(dim=(1, 2)) +
                variance_estimation
            ).mean()

            # 总损失
            loss = loss_dist * 50 + loss_uncertainty

            # ========== 反向传播 ==========
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model_initializer.parameters(), 1.)
            self.opt.step()

            count += 1
            if self.cfg.debug and count == 2:
                break

        return loss_total/count, loss_dt/count, loss_dc/count


    def _test_single_epoch(self):
        """
        单轮测试
        """
        performance = {'FDE': [0, 0, 0, 0], 'ADE': [0, 0, 0, 0]}
        samples = 0

        # 设置随机种子确保可复现
        def prepare_seed(rand_seed):
            np.random.seed(rand_seed)
            random.seed(rand_seed)
            torch.manual_seed(rand_seed)
            torch.cuda.manual_seed_all(rand_seed)
        prepare_seed(0)

        count = 0
        with torch.no_grad():
            for data in self.test_loader:
                # 数据预处理
                batch_size, traj_mask, past_traj, fut_traj = self.data_preprocess(data)

                # 初始化器前向传播
                sample_prediction, mean_estimation, variance_estimation = self.model_initializer(
                    past_traj, traj_mask)

                # 处理采样
                sample_prediction = (
                    torch.exp(variance_estimation/2)[..., None, None] *
                    sample_prediction /
                    sample_prediction.std(dim=1).mean(dim=(1, 2))[:, None, None, None]
                )
                loc = sample_prediction + mean_estimation[:, None]

                # 加速去噪
                pred_traj = self.p_sample_loop_accelerate(past_traj, traj_mask, loc)

                # 复制真实轨迹用于比较
                fut_traj = fut_traj.unsqueeze(1).repeat(1, 20, 1, 1)  # (b*n, 20, 20, 2)

                # 计算距离
                distances = torch.norm(fut_traj - pred_traj, dim=-1) * self.traj_scale

                # 计算 ADE 和 FDE（1s, 2s, 3s, 4s）
                for time_i in range(1, 5):
                    # ADE: Average Displacement Error（前 time_i 秒的平均误差）
                    ade = (distances[:, :, :5*time_i]).mean(dim=-1).min(dim=-1)[0].sum()
                    # FDE: Final Displacement Error（第 time_i 秒的终点误差）
                    fde = (distances[:, :, 5*time_i-1]).min(dim=-1)[0].sum()
                    performance['ADE'][time_i-1] += ade.item()
                    performance['FDE'][time_i-1] += fde.item()

                samples += distances.shape[0]
                count += 1

        return performance, samples


    def save_data(self):
        """
        保存可视化数据
        """
        model_path = './results/checkpoints/led_vis.p'
        model_dict = torch.load(model_path, map_location=torch.device('cpu'))['model_initializer_dict']
        self.model_initializer.load_state_dict(model_dict)

        def prepare_seed(rand_seed):
            np.random.seed(rand_seed)
            random.seed(rand_seed)
            torch.manual_seed(rand_seed)
            torch.cuda.manual_seed_all(rand_seed)
        prepare_seed(0)

        root_path = './visualization/data/'

        with torch.no_grad():
            for data in self.test_loader:
                _, traj_mask, past_traj, _ = self.data_preprocess(data)

                sample_prediction, mean_estimation, variance_estimation = self.model_initializer(
                    past_traj, traj_mask)

                torch.save(sample_prediction, root_path+'p_var.pt')
                torch.save(mean_estimation, root_path+'p_mean.pt')
                torch.save(variance_estimation, root_path+'p_sigma.pt')

                sample_prediction = (
                    torch.exp(variance_estimation/2)[..., None, None] *
                    sample_prediction /
                    sample_prediction.std(dim=1).mean(dim=(1, 2))[:, None, None, None]
                )
                loc = sample_prediction + mean_estimation[:, None]

                pred_traj = self.p_sample_loop_accelerate(past_traj, traj_mask, loc)
                pred_mean = self.p_sample_loop_mean(past_traj, traj_mask, mean_estimation)

                torch.save(data['pre_motion_3D'], root_path+'past.pt')
                torch.save(data['fut_motion_3D'], root_path+'future.pt')
                torch.save(pred_traj, root_path+'prediction.pt')
                torch.save(pred_mean, root_path+'p_mean_denoise.pt')

                raise ValueError  # 只处理第一批数据


    def test_single_model(self):
        """
        使用预训练模型进行单次测试

        加载 results/checkpoints/led_new.p 并计算指标
        """
        model_path = './results/checkpoints/led_new.p'
        model_dict = torch.load(model_path, map_location=torch.device('cpu'))['model_initializer_dict']
        self.model_initializer.load_state_dict(model_dict)

        performance = {'FDE': [0, 0, 0, 0], 'ADE': [0, 0, 0, 0]}
        samples = 0

        print_log(model_path, log=self.log)

        def prepare_seed(rand_seed):
            np.random.seed(rand_seed)
            random.seed(rand_seed)
            torch.manual_seed(rand_seed)
            torch.cuda.manual_seed_all(rand_seed)
        prepare_seed(0)

        count = 0
        with torch.no_grad():
            for data in self.test_loader:
                batch_size, traj_mask, past_traj, fut_traj = self.data_preprocess(data)

                sample_prediction, mean_estimation, variance_estimation = self.model_initializer(
                    past_traj, traj_mask)

                sample_prediction = (
                    torch.exp(variance_estimation/2)[..., None, None] *
                    sample_prediction /
                    sample_prediction.std(dim=1).mean(dim=(1, 2))[:, None, None, None]
                )
                loc = sample_prediction + mean_estimation[:, None]

                pred_traj = self.p_sample_loop_accelerate(past_traj, traj_mask, loc)

                fut_traj = fut_traj.unsqueeze(1).repeat(1, 20, 1, 1)
                distances = torch.norm(fut_traj - pred_traj, dim=-1) * self.traj_scale

                for time_i in range(1, 5):
                    ade = (distances[:, :, :5*time_i]).mean(dim=-1).min(dim=-1)[0].sum()
                    fde = (distances[:, :, 5*time_i-1]).min(dim=-1)[0].sum()
                    performance['ADE'][time_i-1] += ade.item()
                    performance['FDE'][time_i-1] += fde.item()
                samples += distances.shape[0]
                count += 1

        for time_i in range(4):
            print_log(
                f'--ADE({time_i+1}s): {performance["ADE"][time_i]/samples:.4f}\t'
                f'--FDE({time_i+1}s): {performance["FDE"][time_i]/samples:.4f}',
                log=self.log)
