import torch
import math
import matplotlib.pyplot as plt
import os
from tqdm import tqdm

class NoamScheduler:
    """
    实现 Transformer 论文中的学习率调度策略 (Noam 调度)。
    它在预热阶段线性增加学习率，然后按步数平方根的倒数进行衰减。
    """
    def __init__(self, optimizer, d_model, warmup_steps=4000):
        self.optimizer = optimizer
        self.d_model = d_model
        self.warmup_steps = warmup_steps
        self._step = 0
        self.rate = 0  # 当前学习率

    def step(self):
        """更新步数并调整优化器的学习率。"""
        self._step += 1
        # 根据 Noam 策略计算当前学习率
        rate = self.rate = self._compute_rate()
        
        # 将新学习率应用到优化器
        for p in self.optimizer.param_groups:
            p['lr'] = rate

    def _compute_rate(self):
        """计算当前步数的学习率。"""
        step = self._step
        # 公式: rate = d_model^-0.5 * min(step^-0.5, step * warmup_steps^-1.5)
        return (self.d_model ** (-0.5) * min(step ** (-0.5), step * (self.warmup_steps ** (-1.5))))

def save_checkpoint(model, optimizer, epoch, path, is_best=False):
    """
    保存模型的当前状态 (检查点)。
    
    Args:
        model (nn.Module): 模型实例。
        optimizer (optim.Optimizer): 优化器实例。
        epoch (int): 当前训练的轮次。
        path (str): 基础保存路径 (通常是 results/run_name/)
        is_best (bool): 是否是迄今为止最佳模型。
    """
    state = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }
    
    # 确保保存目录存在
    os.makedirs(path, exist_ok=True)
    
    # 保存最新检查点
    checkpoint_path = os.path.join(path, f'checkpoint_epoch_{epoch}.pt')
    torch.save(state, checkpoint_path)
    print(f"✅ 模型状态已保存到: {checkpoint_path}")
    
    # 如果是最佳模型，额外保存一个固定名称的副本供 test.py 使用
    if is_best:
        best_path = os.path.join(path, 'best_model.pt')
        torch.save(state, best_path)
        print(f"⭐ 发现最佳模型，已保存到: {best_path}")


def load_checkpoint(model, optimizer, path, device):
    """
    从检查点文件加载模型状态。
    
    Returns:
        int: 下一个开始训练的 epoch 编号。
    """
    if not os.path.exists(path):
        print(f"❌ 警告：未找到检查点文件: {path}，从头开始训练。")
        return 0
        
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_epoch = checkpoint['epoch'] + 1
    
    print(f"✅ 成功从 epoch {checkpoint['epoch']} 加载模型。下一轮从 {start_epoch} 开始。")
    return start_epoch





def plot_training_curve(train_losses, valid_perplexities, save_path):
    """
    绘制训练损失和验证困惑度曲线。
    
    Args:
        train_losses (list): 每 epoch 的平均训练损失。
        valid_perplexities (list): 每 epoch 的验证困惑度。
        save_path (str): 图像保存路径 (例如: results/run_name/curves.png)。
    """
    fig, ax1 = plt.subplots(figsize=(10, 6))

    epochs = range(1, len(train_losses) + 1)

    # 绘制训练损失 (左Y轴)
    color = 'tab:red'
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Train Loss', color=color)
    ax1.plot(epochs, train_losses, color=color, label='Train Loss')
    ax1.tick_params(axis='y', labelcolor=color)

    # 绘制验证困惑度 (右Y轴)
    ax2 = ax1.twinx()  
    color = 'tab:blue'
    ax2.set_ylabel('Validation Perplexity', color=color)  
    ax2.plot(epochs, valid_perplexities, color=color, linestyle='--', label='Valid Perplexity')
    ax2.tick_params(axis='y', labelcolor=color)

    fig.tight_layout()  # 调整布局以适应标签
    plt.title('Training and Validation Curve')
    
    # 确保保存目录存在
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    plt.savefig(save_path)
    plt.close()
    print(f"✅ 训练曲线已保存到: {save_path}")




def evaluate(model, dataloader, criterion, device):
    """
    在验证集上评估模型的性能，计算平均损失和困惑度。
    
    Args:
        model (nn.Module): 待评估的 Transformer 模型。
        dataloader (DataLoader): 验证集数据加载器。
        criterion (nn.CrossEntropyLoss): 损失函数。
        device (torch.device): 运行设备 (CPU/CUDA)。
        
    Returns:
        float: 平均困惑度。
    """
    model.eval() # 切换到评估模式
    total_loss = 0
    total_tokens = 0
    
    with torch.no_grad(): # 禁用梯度计算
        for batch in tqdm(dataloader, desc="Evaluating"):
            # 将数据移动到指定设备
            src = batch["src"].to(device)
            tgt = batch["tgt"].to(device)
            src_mask = batch["src_mask"].to(device)
            tgt_mask_padding = batch["tgt_mask"].to(device) # 仅使用填充掩码部分

            # 目标输入和输出
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:] 
            tgt_mask_padding = tgt_mask_padding[:, :, :, :-1] 
            
            # --- 模型前向传播 ---
            # output 形状: (batch_size, seq_len-1, vocab_size)
            output = model(src, tgt_input, src_mask, tgt_mask_padding) 
            
            # 计算损失
            vocab_size = output.size(-1)
            loss = criterion(output.contiguous().view(-1, vocab_size), 
                             tgt_output.contiguous().view(-1))
            
            total_loss += loss.item() * tgt_output.numel()
            total_tokens += tgt_output.numel() # 统计所有 token 数量
            
    # 计算平均损失
    avg_loss = total_loss / total_tokens
    # 困惑度 (Perplexity) = e^(平均损失)
    perplexity = math.exp(avg_loss)
    
    model.train() # 恢复训练模式
    return perplexity, avg_loss
