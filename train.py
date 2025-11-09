import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from datasets import load_from_disk 
from transformers import AutoTokenizer
from functools import partial
import math
import os
import matplotlib.pyplot as plt # 用于绘图
from tqdm import tqdm # 用于 evaluate 函数的进度条

# --- 导入自定义模块 (假设它们在您的项目目录中) ---
from model import TransformerModel 
from utils import NoamScheduler, save_checkpoint, evaluate, plot_training_curve # 导入所有函数

# --- 0. 配置数据路径 ---
TOKENIZED_DATA_PATH = "./tokenized_iwslt2017_data" 
LOCAL_MODEL_PATH = "./opus_mt_files"

# --- 1. 超参数配置 ---
D_MODEL = 128      
N_HEADS = 4         
N_LAYERS = 2        
D_FF = 512          
MAX_SEQ_LEN = 128   
BATCH_SIZE = 64
LEARNING_RATE = 3e-4
DROPOUT = 0.1
SEED = 42
EPOCHS = 20

# 定义语言
SRC_LANG = "en"
TGT_LANG = "de"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"--- 设备信息：Using device: {device} ---")

# 分词器初始化 (确保模型和分词器已本地化)
tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_PATH)
VOCAB_SIZE = tokenizer.vocab_size

# ----------------------------------------------------
# 2. 数据处理和加载 - 仅保留 collate_fn
# ----------------------------------------------------
# NOTE: tokenize_and_prepare 假设在本地预处理脚本中，这里不需要定义

def collate_fn(batch):
    """批处理函数：将批次中的序列填充到相同的长度"""
    input_ids = [item["input_ids"] for item in batch]
    label_ids = [item["labels"] for item in batch]
    pad_id = int(tokenizer.pad_token_id)

    input_ids_padded = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(ids, dtype=torch.long) for ids in input_ids],
        batch_first=True, 
        padding_value=pad_id 
    )
    label_ids_padded = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(ids, dtype=torch.long) for ids in label_ids],
        batch_first=True, 
        padding_value=pad_id 
    )
    
    src_mask = (input_ids_padded != pad_id).unsqueeze(1).unsqueeze(2)
    tgt_mask = (label_ids_padded != pad_id).unsqueeze(1).unsqueeze(2)
    
    return {
        "src": input_ids_padded,
        "tgt": label_ids_padded,
        "src_mask": src_mask,
        "tgt_mask": tgt_mask
    }

# ----------------------------------------------------
# 3. 数据加载（从本地磁盘读取）
# ----------------------------------------------------
print(f"--- 1. 从本地磁盘加载预处理数据: {TOKENIZED_DATA_PATH} ---")

try:
    tokenized_datasets = load_from_disk(TOKENIZED_DATA_PATH)
    tokenized_datasets.set_format('torch') 
except Exception as e:
    print(f"FATAL ERROR: 无法从本地加载数据集。请检查路径 {TOKENIZED_DATA_PATH} 和文件夹结构是否正确。")
    raise e

print("--- 2. 创建 DataLoader ---")

train_dataloader = DataLoader(tokenized_datasets["train"], batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
eval_dataloader = DataLoader(tokenized_datasets["validation"], batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

# ----------------------------------------------------
# 4. 模型初始化和训练主函数
# ----------------------------------------------------

def train_model():
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)
    print(f"--- 启动训练：Using device: {device} ---")

    # 初始化模型
    model = TransformerModel(
        src_vocab_size=VOCAB_SIZE, 
        tgt_vocab_size=VOCAB_SIZE, 
        d_model=D_MODEL, 
        n_heads=N_HEADS, 
        n_layers=N_LAYERS, 
        d_ff=D_FF, 
        max_seq_len=MAX_SEQ_LEN, 
        dropout=DROPOUT
    ).to(device)

    # 初始化权重
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)

    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.98), eps=1e-9)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
    scheduler = NoamScheduler(optimizer, D_MODEL, warmup_steps=4000)

    best_val_loss = float('inf') 
    SAVE_PATH = "results/base_run" 
    
    # 【新增】用于存储绘图数据的列表
    train_losses_history = []
    valid_perplexities_history = []
    
    print(f"--- 启动 {N_LAYERS} 层 Encoder-Decoder Transformer 训练 ---")
    
    # --- 训练循环 ---
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        
        for batch in train_dataloader:
            # 转移数据到 GPU
            src = batch["src"].to(device)
            tgt = batch["tgt"].to(device)
            src_mask = batch["src_mask"].to(device)
            tgt_mask = batch["tgt_mask"].to(device)

            # 目标输入/输出 (移除头尾词元)
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:] 
            
            # 截断 tgt_mask (128 -> 127)
            tgt_mask = tgt_mask[:, :, :, :-1] 

            optimizer.zero_grad()
            output = model(src, tgt_input, src_mask, tgt_mask) 
            
            # 计算损失
            loss = criterion(output.contiguous().view(-1, VOCAB_SIZE), tgt_output.contiguous().view(-1))
            
            # 反向传播
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        # --- 5. 评估与记录 ---
        avg_train_loss = total_loss / len(train_dataloader)
        
        # 验证集评估
        model.eval()
        with torch.no_grad():
            perplexity, avg_val_loss = evaluate(model, eval_dataloader, criterion, device) 
        
        # 【新增】记录历史数据
        train_losses_history.append(avg_train_loss)
        valid_perplexities_history.append(perplexity)
        
        print(f"\nEpoch {epoch+1}/{EPOCHS}:")
        print(f"  Train Loss: {avg_train_loss:.4f}")
        print(f"  Validation Loss: {avg_val_loss:.4f}, Perplexity: {perplexity:.2f}")

        # 检查点保存
        is_best = avg_val_loss < best_val_loss
        
        if is_best:
            best_val_loss = avg_val_loss
        
        save_checkpoint(
            model=model, 
            optimizer=optimizer, 
            epoch=epoch, 
            path=SAVE_PATH,  
            is_best=is_best
        )
        
    print("--- 训练完成 ---")
    
    # ----------------------------------------------------
    # 【新增】训练完成后调用绘图函数
    # ----------------------------------------------------
    try:
        plot_training_curve(
            train_losses_history, 
            valid_perplexities_history, 
            os.path.join(SAVE_PATH, "training_curves.png")
        )
    except Exception as e:
        print(f"❌ 警告：绘图失败。请检查 matplotlib 和 os 模块是否正确导入。错误: {e}")


if __name__ == "__main__":
    train_model()