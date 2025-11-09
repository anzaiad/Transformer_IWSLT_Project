from transformers import AutoTokenizer
# 下载模型和分词器文件到本地指定目录
tokenizer = AutoTokenizer.from_pretrained(
    "Helsinki-NLP/opus-mt-de-en", 
    # 指定一个本地路径用于保存文件
    cache_dir="./opus_mt_files" 
)
# 也可以直接使用 save_pretrained 方法保存到指定目录
tokenizer.save_pretrained("./opus_mt_files")