import torch
from datasets import load_dataset, load_from_disk
from transformers import AutoTokenizer
from functools import partial
import os

# ----------------------------------------------------
# 1. 超参数配置 (必须与 train.py 保持一致)
# ----------------------------------------------------
SRC_LANG = "en"
TGT_LANG = "de"
MAX_SEQ_LEN = 128
# 定义保存数据的本地路径
OUTPUT_DIR = "./tokenized_iwslt2017_data"

# ----------------------------------------------------
# 2. 分词器和数据处理函数
# ----------------------------------------------------

# 定义分词器 (本地下载模型)
print("--- 1. 初始化分词器并下载模型配置 ---")
tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-de")

# ----------------------------------------------------
# A. 分词函数 (用于 datasets.map)
# ----------------------------------------------------
def tokenize_and_prepare(examples, tokenizer, SRC_LANG, TGT_LANG, MAX_SEQ_LEN):
    """对源语言和目标语言进行分词、截断和填充"""
    
    # 从嵌套的 'translation' 键中提取文本
    source_texts = [item[SRC_LANG] for item in examples['translation']]
    target_texts = [item[TGT_LANG] for item in examples['translation']]
    
    # 对源语言进行分词（模型输入）
    model_inputs = tokenizer(
        source_texts, 
        max_length=MAX_SEQ_LEN, 
        truncation=True
        # 注意：不进行填充（padding）
    )
    
    # 对目标语言（标签）进行分词
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            target_texts, 
            max_length=MAX_SEQ_LEN, 
            truncation=True
        )

    # 将标签 ID (input_ids) 作为 "labels" 键添加到返回的字典中
    model_inputs["labels"] = labels["input_ids"] 
    
    return model_inputs

# ----------------------------------------------------
# 3. 数据下载、处理和保存
# ----------------------------------------------------
print(f"--- 2. 启动数据集下载 ({MAX_SEQ_LEN} tokens) ---")

# 加载 IWSLT2017 数据集 (这里是实际的下载步骤)
try:
    raw_datasets = load_dataset('IWSLT/iwslt2017', 'iwslt2017-en-de')
except Exception as e:
    print(f"FATAL ERROR: 数据集下载失败。请检查网络和VPN/代理设置。错误: {e}")
    exit()

# 预绑定参数
tokenize_fn = partial(
    tokenize_and_prepare, 
    tokenizer=tokenizer, 
    SRC_LANG=SRC_LANG, 
    TGT_LANG=TGT_LANG, 
    MAX_SEQ_LEN=MAX_SEQ_LEN 
)

print("--- 3. 对数据集进行分词处理 (Map) ---")

# 对数据集进行分词处理 
tokenized_datasets = raw_datasets.map(
    tokenize_fn,
    batched=True,
    remove_columns=['translation'] 
)

print(f"--- 4. 将分词结果保存到本地路径: {OUTPUT_DIR} ---")

# 检查输出目录是否存在
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
    
# 保存分词后的数据集 (包含 train, validation, test 三个拆分)
tokenized_datasets.save_to_disk(OUTPUT_DIR)

print("\n✅ 数据集已成功处理和保存！")
print("下一步：请将 'tokenized_iwslt2017_data' 文件夹上传到服务器。")