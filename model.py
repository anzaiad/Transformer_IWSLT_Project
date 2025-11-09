import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def scaled_dot_product_attention(Q, K, V, mask=None):
    d_k = Q.size(-1)
    scores = torch.matmul(Q, K.transpose(-2, -1))
    scores = scores / torch.sqrt(torch.tensor(d_k, dtype=torch.float32))
    if mask is not None:
        # mask = mask.unsqueeze(1) # 适配多头 (如果 mask 只有 2D，需要扩展)
        scores = scores.masked_fill(mask == 0, -1e9)
    attn = F.softmax(scores, dim=-1)
    output = torch.matmul(attn, V)
    return output, attn

# 1. MultiHeadAttention (多头自注意力)
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, h, dropout=0.1):
        super(MultiHeadAttention, self).__init__()
        assert d_model % h == 0
        self.d_k = d_model // h
        self.h = h
        # 【关键修改点】：将 d_model 显式保存到实例变量，确保 forward 方法中可用
        self.d_model = d_model  
        
        # linears 用于投影 Q, K, V
        self.linears = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(3)])
        
        # 最后的输出线性层
        self.output_linear = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        nbatches = query.size(0)
        
        # 1. 线性投影并分头
        # Q, K, V 形状: (nbatches, seq_len, d_model)
        Q, K, V = [l(x) for l, x in zip(self.linears, (query, key, value))]
        
        def split_heads(x):
            # 将 d_model 分割成 h * d_k，并调换维度
            # 形状变化: (nbatches, seq_len, d_model) -> (nbatches, seq_len, h, d_k) 
            # -> (nbatches, h, seq_len, d_k)
            return x.view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
            
        Q, K, V = [split_heads(x) for x in (Q, K, V)]

        # 2. 并行计算注意力
        # x 形状: (nbatches, h, seq_len, d_k)
        x, _ = scaled_dot_product_attention(Q, K, V, mask=mask)

        # 3. 拼接与最终投影
        # 调换维度: (nbatches, seq_len, h, d_k)
        x = x.transpose(1, 2).contiguous() 
        # 拼接: 将 h * d_k 重新合并为 d_model
        x = x.view(nbatches, -1, self.d_model) # 【使用 self.d_model】
        
        return self.output_linear(self.dropout(x))

# 2. PositionWiseFeedForward (位置前馈网络)
class PositionWiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(PositionWiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU() 

    def forward(self, x):
        return self.w_2(self.dropout(self.relu(self.w_1(x))))

# 3. SublayerConnection (残差连接与层归一化)
class SublayerConnection(nn.Module):
    def __init__(self, size, dropout):
        super(SublayerConnection, self).__init__()
        self.norm = nn.LayerNorm(size) # size 即 d_model
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        # LayerNorm(x + Dropout(Sublayer(x)))
        return self.norm(x + self.dropout(sublayer(x)))

# 4. PositionalEncoding (位置编码)
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model, dtype=torch.float)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0) 
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x 形状: (batch_size, seq_len, d_model)
        x = x + self.pe [:, :x.size(1), :].clone().detach().requires_grad_(False).to(x.device)
        return self.dropout(x)


# -----------------------------------------------------
#                  Transformer Block
# -----------------------------------------------------

# 5. Encoder Block (编码器层)
class EncoderLayer(nn.Module):
    """
    Encoder Layer 包含 1. MHA; 2. FFN
    每个子层后都有 Add & Norm
    """
    def __init__(self, size, self_attn, feed_forward, dropout):
        super(EncoderLayer, self).__init__()
        self.self_attn = self_attn        # MultiHeadAttention
        self.feed_forward = feed_forward  # PositionWiseFeedForward
        self.sublayer = nn.ModuleList([SublayerConnection(size, dropout) for _ in range(2)])
        self.size = size                  # d_model

    def forward(self, x, mask):
        # 1. 自注意力层 (Self-Attention)
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, mask))
        # 2. 前馈网络层 (Feed-Forward)
        return self.sublayer[1](x, self.feed_forward)

# 6. Decoder Block (解码器层)
class DecoderLayer(nn.Module):
    """
    Decoder Layer 包含 1. Masked MHA; 2. Encoder-Decoder MHA; 3. FFN
    每个子层后都有 Add & Norm
    """
    def __init__(self, size, self_attn, src_attn, feed_forward, dropout):
        super(DecoderLayer, self).__init__()
        self.size = size
        self.self_attn = self_attn      # Masked Self-Attention
        self.src_attn = src_attn        # Encoder-Decoder Attention
        self.feed_forward = feed_forward
        # 两个注意力层 + 一个 FFN 层，共三个子层
        self.sublayer = nn.ModuleList([SublayerConnection(size, dropout) for _ in range(3)])

    def forward(self, x, memory, src_mask, tgt_mask):
        m = memory # Encoder 输出 (Key, Value)
        
        # 1. Masked Self-Attention (仅关注当前及之前的位置)
        x = self.sublayer[0](x, lambda x: self.self_attn(x, x, x, tgt_mask))
        
        # 2. Encoder-Decoder Attention (Query来自Decoder, K/V来自Encoder)
        # 注意力的 K, V 使用 Encoder 的输出 (memory)
        x = self.sublayer[1](x, lambda x: self.src_attn(x, m, m, src_mask))
        
        # 3. Position-Wise FFN
        return self.sublayer[2](x, self.feed_forward)


# -----------------------------------------------------
#                  完整的 Transformer 模型
# -----------------------------------------------------

class TransformerModel(nn.Module):
    """
    核心 Transformer 模型 (Encoder-Decoder 结构)
    """
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model, n_heads, n_layers, d_ff, dropout, max_seq_len):
        super(TransformerModel, self).__init__()
        
        # 1. 通用模块初始化
        c = nn.Parameter(torch.Tensor([d_model])) # 用于Embedding层的缩放
        attn = MultiHeadAttention(d_model, n_heads, dropout)
        ff = PositionWiseFeedForward(d_model, d_ff, dropout)
        pos_emb = PositionalEncoding(d_model, dropout, max_seq_len)
        
        # 2. Embedding 层
        self.src_embed = nn.Sequential(nn.Embedding(src_vocab_size, d_model), pos_emb)
        self.tgt_embed = nn.Sequential(nn.Embedding(tgt_vocab_size, d_model), pos_emb)

        # 3. Encoder 部分
        encoder_layer = EncoderLayer(d_model, MultiHeadAttention(d_model, n_heads, dropout), 
                                     PositionWiseFeedForward(d_model, d_ff, dropout), dropout)
        self.encoder = nn.ModuleList([encoder_layer for _ in range(n_layers)])
        self.encoder_norm = nn.LayerNorm(d_model) # 最终的 LayerNorm

        # 4. Decoder 部分
        decoder_layer = DecoderLayer(d_model, MultiHeadAttention(d_model, n_heads, dropout), 
                                     MultiHeadAttention(d_model, n_heads, dropout), # src_attn
                                     PositionWiseFeedForward(d_model, d_ff, dropout), dropout)
        self.decoder = nn.ModuleList([decoder_layer for _ in range(n_layers)])
        self.decoder_norm = nn.LayerNorm(d_model) # 最终的 LayerNorm
        
        # 5. 线性输出层 (将 d_model 映射回词汇表大小)
        self.generator = nn.Linear(d_model, tgt_vocab_size)
        
        # 初始化权重 (已在 train.py 中处理，但这里可以设置默认值)

    def forward(self, src, tgt, src_mask, tgt_mask):
        """
        Args:
            src (Tensor): 源语言输入 (德语)
            tgt (Tensor): 目标语言输入 (英语，带起始标记<sos>)
            src_mask (Tensor): 源语言填充掩码
            tgt_mask (Tensor): 目标语言填充掩码 + Look-ahead 掩码 (在 forward 中创建 Look-ahead)
        """
        # 1. Encoder (编码器)
        memory = self.encode(src, src_mask) 
        # 2. Decoder (解码器)
        output = self.decode(memory, src_mask, tgt, tgt_mask)
        # 3. Generator (输出层)
        return self.generator(output)

    def encode(self, src, src_mask):
        """
        运行 Encoder 模块，将源序列 (src) 编码为内存张量 (memory)。
        """
        # 1. 明确提取 d_model 的值 (Python int)
        d_model_val = self.src_embed[0].embedding_dim
        
        # 2. 【使用 torch.sqrt 修正】：计算缩放因子
        
        # a. 将 Python int 转换为位于 'src' 相同设备上的 PyTorch Tensor
        # 使用 src.dtype 确保数据类型匹配 (通常是 torch.float32)
        sqrt_d_model = torch.tensor(d_model_val, 
                                    dtype=src.dtype, 
                                    device=src.device)
        
        # b. 对 Tensor 进行求根操作
        scale_factor_tensor = torch.sqrt(sqrt_d_model)
        
        # 3. 词嵌入并缩放: 将 Tensor x 乘以 Tensor scale_factor
        # 这一步是 Tensor * Tensor，避免了 Linter 对 Module 属性的误判。
        x = self.src_embed[0](src) * scale_factor_tensor
        
        # 4. 位置编码
        x = self.src_embed[1](x)
        
        # 5. 堆叠的 Encoder Layer
        for layer in self.encoder:
            x = layer(x, src_mask)
            
        return self.encoder_norm(x) # 最终 LayerNorm

    def decode(self, memory, src_mask, tgt, tgt_mask):
        """
        运行 Decoder 模块。
        """
        # 1. 明确提取 d_model 的值 (Python int)
        d_model_val = self.tgt_embed[0].embedding_dim
        
        # 2. 计算缩放因子 (使用最安全的方法)
        
        # 构造缩放张量：使用模型参数的设备和默认浮点类型 (如 torch.float32)
        # 我们使用一个已经位于正确设备上的参数 (如 tgt.device) 来构造张量
        sqrt_d_model = torch.tensor(d_model_val, 
                                    device=tgt.device,
                                    dtype=torch.float) 
        
        # 然后进行求根操作
        sqrt_d_model = sqrt_d_model.sqrt()

        # 3. 词嵌入并缩放
        x = self.tgt_embed[0](tgt) * sqrt_d_model
        
        # 4. 位置编码
        x = self.tgt_embed[1](x)

        # 5. 生成 Look-ahead Mask: 确保 mask 在正确设备上
        # 修复：确保 subsequent_mask 的输出位于 tgt.device
        # (注意：如果 subsequent_mask 内部使用了 self.device，这里不需要额外的 .to(tgt.device))
        tgt_mask = tgt_mask & self.subsequent_mask(tgt.size(1)).to(tgt.device)
        
        # 6. 堆叠的 Decoder Layer
        for layer in self.decoder:
            x = layer(x, memory, src_mask, tgt_mask)
            
        return self.decoder_norm(x) # 最终 LayerNorm

    def subsequent_mask(self, size):
        """
        生成上三角矩阵 Look-ahead Mask，用于屏蔽未来信息。
        （这个函数通常放在 TransformerModel 内部，以方便访问设备。）
        """
        attn_shape = (1, size, size)
        # torch.triu 确保只关注当前和之前的位置 (对角线以上为1，即屏蔽)
        # Mask 约定：0 表示不屏蔽（保留），1 表示屏蔽。
        # 这里返回的是一个 True/False Mask，通常 False/0 表示需要屏蔽 (-1e9)
        subsequent_mask = torch.triu(torch.ones(attn_shape), diagonal=1).to(self.device)
        return subsequent_mask == 0 # 0 (False) 表示需要屏蔽 (-1e9)
        
    @property
    def device(self):
        """辅助属性，获取模型参数所在的设备"""
        return next(self.parameters()).device