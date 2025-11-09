Transformer 机器翻译实验复现指南 (IWSLT 2017)

本项目实现了基于 PyTorch 的 Encoder-Decoder Transformer 机器翻译模型，并在 IWSLT 2017 德语-英语 (en-de) 数据集上进行训练和评估。

由于在远程服务器上可能存在网络连接和资源限制，本指南采用本地处理、服务器训练的模式，以确保实验的可复现性。

1. 项目结构

仓库包含以下核心文件：

train.py 训练主脚本，负责模型初始化、训练循环、评估和检查点保存。

test.py 评估主脚本，用于加载最佳模型并在测试集上报告最终性能。

model.py Transformer 模型的架构定义。

utils.py 辅助函数，包含检查点保存/加载、评估 (evaluate) 和绘图 (plot_training_curve)。

requirements.txt 实验所需的所有 Python 依赖库列表。

data.py 数据准备脚本。 用于在本地下载数据集、分词和预处理。

opus.py 分词器下载脚本。 用于在本地下载分词器配置文件。

2. 环境设置 (Environment Setup)

本项目推荐使用 Conda 环境进行管理：

创建新环境：

conda create -n transformer_fixed python=3.10 -y
conda activate transformer_fixed

安装依赖项：

# 确保 PyTorch 根据您的 GPU (CUDA) 版本安装
# 例如，使用 CUDA 11.8:
pip install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu118](https://download.pytorch.org/whl/cu118)

# 安装所有其他依赖 (包含 transformers, datasets, numpy==1.25.2 等)
pip install -r requirements.txt


3. 数据与模型本地化准备 (Data & Model Localization)

由于服务器网络不稳定，我们必须在本地机器上完成数据的下载和预处理，然后上传到服务器。

步骤 3.1: 下载分词器文件 (运行 opus.py)

在本地终端（网络环境良好）执行：

python opus.py

产物： 生成 ./opus_mt_files 文件夹。

步骤 3.2: 下载和分词数据集 (运行 data.py)

在本地终端执行：

python data.py

产物： 生成 ./tokenized_iwslt2017_data 文件夹。

步骤 3.3: 上传文件到服务器

将以下两个文件夹上传到您的服务器项目根目录 (/home/janie/transform):

opus_mt_files

tokenized_iwslt2017_data

4. 实验复现 (Experiment Reproduction)

在服务器上，进入项目目录，并确保环境已激活 (conda activate transformer_fixed)。

4.1 启动训练

该命令将启动 Transformer 模型的训练，并在每个 Epoch 结束后在验证集上进行评估和保存检查点。

# 可选：设置环境变量以优化 GPU 内存分配
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 启动训练主脚本
python train.py


输出： 结果文件 (包括 best_model.pt 和 training_curves.png) 将保存在 ./results/base_run/ 目录下。

4.2 最终评估

训练完成后，使用 test.py 脚本加载性能最佳的模型，并在测试集上报告最终性能指标 (Loss 和 Perplexity)。

python test.py
