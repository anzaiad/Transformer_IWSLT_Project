import torch
import torch.nn as nn
from datasets import load_from_disk # 从本地磁盘加载数据集
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from functools import partial 

# 假设所有模型组件和工具函数都已实现
from model import TransformerModel 
from utils import evaluate # 导入评估函数
from train import collate_fn # 导入在 train.py 中定义的批处理函数

# --- 0. 路径和配置 (必须与 train.py 保持一致) ---
TOKENIZED_DATA_PATH = "./tokenized_iwslt2017_data" # 预处理数据集的本地路径
LOCAL_MODEL_PATH = "./opus_mt_files" # 分词器和模型配置的本地路径
CHECKPOINT_PATH = "results/base_run/best_model.pt" # 训练后最佳模型的路径

# --- 1. 超参数配置 (必须与 train.py 完全一致) ---
D_MODEL = 128
N_HEADS = 4
N_LAYERS = 2
D_FF = 512
MAX_SEQ_LEN = 128   # 必须使用 128
BATCH_SIZE = 64
SRC_LANG = "en"     # 源语言 (与 train.py 一致)
TGT_LANG = "de"     # 目标语言 (与 train.py 一致)
DROPOUT = 0.1       # Dropout 参数


def test_model():
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. 初始化分词器和数据集
    print("--- 1. 初始化分词器和数据集 ---")
    
    # 分词器从本地加载 (确保不再连接网络)
    tokenizer = AutoTokenizer.from_pretrained(LOCAL_MODEL_PATH)
    VOCAB_SIZE = len(tokenizer)

    # 【关键修改】从本地加载预处理数据
    try:
        tokenized_datasets = load_from_disk(TOKENIZED_DATA_PATH)
        # 确保数据集转换为 PyTorch tensor 格式
        tokenized_datasets.set_format('torch') 
        print(f"✅ 成功从本地加载数据集: {TOKENIZED_DATA_PATH}")
    except Exception as e:
        print(f"❌ 错误：无法从本地加载数据集。请确认路径 {TOKENIZED_DATA_PATH} 是否正确。")
        raise e

    # 使用 'validation' 拆分进行测试
    test_dataloader = DataLoader(
        tokenized_datasets["test"],
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn
    )

    # 2. 初始化模型
    print("--- 2. 初始化模型 ---")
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

    # 3. 加载模型权重
    print("--- 3. 加载模型权重 ---")
    try:
        # 加载最佳模型权重
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        # 评估模式
        model.eval() 
        print(f"✅ 成功加载模型权重: {CHECKPOINT_PATH}")
    except FileNotFoundError:
        print(f"❌ 错误：未找到模型权重文件 {CHECKPOINT_PATH}。请先运行训练脚本（train.py）。")
        return

    # 4. 定义损失函数
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)

    # 5. 执行评估
    print("--- 4. 执行评估 ---")
    # 假设 utils.evaluate 函数签名是: evaluate(model, dataloader, criterion, device)
    # NOTE: evaluate 函数应该在内部处理 tgt_input/tgt_output 的切分逻辑
    
    try:
        perplexity, avg_loss = evaluate(model, test_dataloader, criterion, device)
        
        print("\n--- 测试结果 ---")
        print(f"测试集平均损失 (Average Loss): {avg_loss:.4f}")
        print(f"困惑度 (Perplexity): {perplexity:.2f}")
        print("----------------")
    except Exception as e:
        print(f"❌ 评估过程中发生错误：{e}")
        print("请检查 utils.py 中的 evaluate 函数的实现逻辑。")


if __name__ == "__main__":
    test_model()