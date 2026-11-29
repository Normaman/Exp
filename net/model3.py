## AdaIR: Adaptive All-in-One Image Restoration via Frequency Mining and Modulation (Optimized Version)
## Modified for Asymmetric Attention, Soft Masking, and Gated Skip Connections

import torch
import torch.nn as nn
import torch.nn.functional as F
import numbers
from einops import rearrange

##########################################################################
## Layer Norm (层归一化)
## 在底层视觉任务中，LayerNorm 比 BatchNorm 更稳定，不受 Batch Size 小的影响。

def to_3d(x):
    # 将 4D 张量转换为 3D 张量，用于在特征维度（C）上进行归一化
    # 输入: B, C, H, W -> 输出: B, H*W, C
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x,h,w):
    # 将 3D 张量还原为 4D 张量
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)

class BiasFree_LayerNorm(nn.Module):
    # 无偏置的层归一化，能稍微减少参数量，通常在 Restormer 架构中使用
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        # 仅计算方差进行归一化，不减去均值
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma+1e-5) * self.weight

class WithBias_LayerNorm(nn.Module):
    # 标准的带有可学习偏置的层归一化
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma+1e-5) * self.weight + self.bias

class LayerNorm(nn.Module):
    # 封装类，处理 4D 张量 (B, C, H, W)
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type =='BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)

##########################################################################
## GDFN: Gated-Dconv Feed-Forward Network (门控深度可分离前馈网络)
class FeedForward(nn.Module):
    # 替代传统 Transformer 中的 MLP。引入了深度可分离卷积 (DWConv) 提取局部特征
    # 并使用基于 GELU 的门控机制 (Gating)，过滤无用特征。
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        
        # 1x1 卷积升维，通道数膨胀为 2 倍 hidden_features (为了后续劈成两半做门控)
        self.project_in = nn.Conv2d(dim, hidden_features*2, kernel_size=1, bias=bias)
        # 3x3 深度可分离卷积，提取局部空间信息
        self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3, stride=1, padding=1, groups=hidden_features*2, bias=bias)
        # 1x1 卷积降维
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1) # 在通道维度劈成两半
        x = F.gelu(x1) * x2 # 门控机制：一半经过非线性激活后作为另一半的权重
        x = self.project_out(x)
        return x

##########################################################################
## Original MDTA: Multi-DConv Head Transposed Self-Attention (全局通道注意力)
## 适用于浅层：显存占用随分辨率呈线性 O(HW)，擅长捕捉全局光照、雾气等低频退化
class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1)) # 可学习的温度系数，用于缩放 Attention Map

        self.qkv = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        
    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)   
        
        # 将特征重塑为计算通道相关性的形状: B, Head, C_per_head, H*W
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        # L2 归一化，使得注意力计算更稳定
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        # 计算通道协方差矩阵 (Attention Map 尺寸为 C_per_head x C_per_head)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        out = self.project_out(out)
        return out

##########################################################################
## Window Spatial Attention (局部窗口空间注意力)
## 适用于深层：强制网络在 8x8 或 16x16 的局部窗口内寻找精细纹理（如雨滴、边缘）的依赖关系。
## 极大地节省了显存，使得 RTX 4060 能应对更高分辨率的训练。
class WindowAttention(nn.Module):
    def __init__(self, dim, num_heads, bias, window_size=8):
        super(WindowAttention, self).__init__()
        self.num_heads = num_heads
        self.window_size = window_size
        self.scale = (dim // num_heads) ** -0.5 # 标准的缩放因子
        
        self.qkv = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        
    def forward(self, x):
        B, C, H, W = x.shape
        
        # 动态 Padding，确保特征图的长宽能被 window_size 整除
        pad_h = (self.window_size - H % self.window_size) % self.window_size
        pad_w = (self.window_size - W % self.window_size) % self.window_size
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))
            
        _, _, H_pad, W_pad = x.shape
        
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        
        # 核心改动：将整张图划分为 (H/wh * W/ww) 个独立的窗口，并在窗口内部计算空间自注意力
        q = rearrange(q, 'b (head c) (h wh) (w ww) -> (b h w) head (wh ww) c', head=self.num_heads, wh=self.window_size, ww=self.window_size)
        k = rearrange(k, 'b (head c) (h wh) (w ww) -> (b h w) head (wh ww) c', head=self.num_heads, wh=self.window_size, ww=self.window_size)
        v = rearrange(v, 'b (head c) (h wh) (w ww) -> (b h w) head (wh ww) c', head=self.num_heads, wh=self.window_size, ww=self.window_size)

        # 空间 Attention Map 尺寸为: (Window_Size^2) x (Window_Size^2)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out = attn @ v
        
        # 将局部窗口拼接回完整的特征图
        out = rearrange(out, '(b h w) head (wh ww) c -> b (head c) (h wh) (w ww)', 
                        b=B, h=H_pad//self.window_size, w=W_pad//self.window_size, wh=self.window_size, ww=self.window_size)
        
        # 移除 Padding
        if pad_h > 0 or pad_w > 0:
            out = out[:, :, :H, :W]
            
        out = self.project_out(out)
        return out

##########################################################################
## Resizing modules (上下采样模块)
## 使用 PixelShuffle(亚像素卷积) 而非插值，避免高频信息的丢失。
class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat//2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelUnshuffle(2))
    def forward(self, x):
        return self.body(x)

class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()
        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat*2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelShuffle(2))
    def forward(self, x):
        return self.body(x)

##########################################################################
## Transformer Block (Modified with attn_type)
## 增加了 `attn_type` 参数，实现“非对称网络设计”。
class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type, attn_type='channel'):
        super(TransformerBlock, self).__init__()
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        
        # 根据所处网络层级，动态分配注意力机制
        if attn_type == 'channel':
            self.attn = Attention(dim, num_heads, bias) # 浅层用
        elif attn_type == 'window':
            self.attn = WindowAttention(dim, num_heads, bias, window_size=8) # 深层用
            
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

##########################################################################
## Channel-Wise Cross Attention (CA) (通道级交叉注意力)
## 用于 FMiM 中，利用频域提取出的引导特征 (y) 去空间主干特征 (x) 中“捞出”对应频段的语义信息。
class Chanel_Cross_Attention(nn.Module):
    def __init__(self, dim, num_head, bias):
        super(Chanel_Cross_Attention, self).__init__()
        self.num_head = num_head
        self.temperature = nn.Parameter(torch.ones(num_head, 1, 1), requires_grad=True)

        self.q = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.q_dwconv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=bias)

        self.kv = nn.Conv2d(dim, dim*2, kernel_size=1, bias=bias)
        self.kv_dwconv = nn.Conv2d(dim*2, dim*2, kernel_size=3, stride=1, padding=1, groups=dim*2, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x, y):
        # x 提供 Q (通常是频域 Mask 过滤后的特征)
        # y 提供 K, V (通常是骨干网络传来的空间特征)
        assert x.shape == y.shape, 'Shapes must match!'
        b, c, h, w = x.shape
        q = self.q_dwconv(self.q(x))
        kv = self.kv_dwconv(self.kv(y))
        k, v = kv.chunk(2, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_head)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_head)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_head)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = q @ k.transpose(-2, -1) * self.temperature
        attn = attn.softmax(dim=-1)
        out = attn @ v
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_head, h=h, w=w)
        out = self.project_out(out)
        return out

##########################################################################
## Overlapped image patch embedding
class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()
        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)
    def forward(self, x):
        return self.proj(x)

##########################################################################
## Modulation Units (H-L, L-H) (频率双向调制单元 FMoM)
class SpatialGate(nn.Module):
    # H-L Unit: 利用高频（边缘/纹理）特征生成空间注意力权重，补偿低频分支。
    def __init__(self):
        super(SpatialGate, self).__init__()
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x):
        max_val = torch.max(x,1,keepdim=True)[0]
        mean_val = torch.mean(x,1,keepdim=True)
        scale = torch.cat((max_val, mean_val), dim=1)
        scale = self.spatial(scale)
        return F.sigmoid(scale)

class ChannelGate(nn.Module):
    # L-H Unit: 利用低频（全局亮暗/对比度）特征生成通道注意力权重，校准高频分支。
    def __init__(self, dim):
        super(ChannelGate, self).__init__()
        self.avg = nn.AdaptiveAvgPool2d((1,1))
        self.max = nn.AdaptiveMaxPool2d((1,1))
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, dim//16, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(dim//16, dim, 1, bias=False)
        )

    def forward(self, x):
        avg_val = self.mlp(self.avg(x))
        max_val = self.mlp(self.max(x))
        scale = avg_val + max_val
        return F.sigmoid(scale)

class FreRefine(nn.Module):
    # 执行交叉相乘
    def __init__(self, dim):
        super(FreRefine, self).__init__()
        self.SpatialGate = SpatialGate()
        self.ChannelGate = ChannelGate(dim)
        self.proj = nn.Conv2d(dim, dim, kernel_size=1)

    def forward(self, low, high):
        spatial_weight = self.SpatialGate(high)
        channel_weight = self.ChannelGate(low)
        high = high * channel_weight
        low = low * spatial_weight
        out = low + high
        return self.proj(out)
    
##########################################################################
## Adaptive Frequency Learning Block (核心模块：改进了张量化高斯软掩码)
class FreModule(nn.Module):
    def __init__(self, dim, num_heads, bias, in_dim=3, deg_dim=64):
        super(FreModule, self).__init__()
        self.conv = nn.Conv2d(in_dim, dim, kernel_size=3, stride=1, padding=1, bias=False)
        self.conv1 = nn.Conv2d(in_dim, dim, kernel_size=3, stride=1, padding=1, bias=False)

        # 可学习残差权重
        self.para1 = nn.Parameter(torch.zeros(dim, 1, 1))
        self.para2 = nn.Parameter(torch.ones(dim, 1, 1))

        self.channel_cross_l = Chanel_Cross_Attention(dim, num_head=num_heads, bias=bias)
        self.channel_cross_h = Chanel_Cross_Attention(dim, num_head=num_heads, bias=bias)
        self.channel_cross_agg = Chanel_Cross_Attention(dim, num_head=num_heads, bias=bias)

        self.frequency_refine = FreRefine(dim)

        # 掩码生成网络 (MGB): 结合了退化先验 (deg_dim)
        self.rate_conv = nn.Sequential(
            nn.Conv2d(dim + deg_dim, dim//8, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim//8, 2, 1, bias=False),
            nn.Sigmoid() # 输出 0~1 的软边界系数
        )

    def forward(self, x, y, deg_emb):
        # x: 原始退化图 (RGB), y: 解码器传来的深层特征, deg_emb: 提取的退化先验
        _, _, H, W = y.size()
        x = F.interpolate(x, (H,W), mode='bilinear') # 将原图下采样到当前层特征尺寸
        
        # 1. 获取物理频域切割出的高低频先验特征
        high_feature, low_feature = self.fft(x, deg_emb) 

        # 2. 从解码器特征中挖掘对应的高低频语义
        high_feature = self.channel_cross_l(high_feature, y)
        low_feature = self.channel_cross_h(low_feature, y)

        # 3. 跨频段双向调制
        agg = self.frequency_refine(low_feature, high_feature)
        
        # 4. 融合回主干网络
        out = self.channel_cross_agg(y, agg)
        return out * self.para1 + y * self.para2

    def shift(self, x):
        # 频谱中心化 (将低频移到图像中心)
        b, c, h, w = x.shape
        return torch.roll(x, shifts=(int(h/2), int(w/2)), dims=(2,3))

    def unshift(self, x):
        # 频谱去中心化
        b, c, h ,w = x.shape
        return torch.roll(x, shifts=(-int(h/2), -int(w/2)), dims=(2,3))

    def fft(self, x, deg_emb):
        """核心工程优化：全张量化软高斯掩码生成 (Tensorized Soft Gaussian Mask)"""
        x = self.conv1(x)
        B, C, H, W = x.shape
        
        # 将特征统计量与退化先验拼接，让 Mask 生成具备“全局视野+任务感知”
        feat_pool = F.adaptive_avg_pool2d(x, 1) # B, C, 1, 1
        condition = torch.cat([feat_pool, deg_emb], dim=1) # B, C+deg_dim, 1, 1
        
        # 预测二维高斯分布的方差 (sigma_x, sigma_y)
        sigmas = self.rate_conv(condition) # B, 2, 1, 1 (范围 0~1)
        sigma_y = (sigmas[:, 0:1, :, :] * (H / 2)).clamp(min=1e-3)
        sigma_x = (sigmas[:, 1:2, :, :] * (W / 2)).clamp(min=1e-3)
        
        # 生成动态坐标网格 (利用 Broadcasting，取代了原先极其低效的 for 循环)
        device = x.device
        grid_y, grid_x = torch.meshgrid(torch.arange(H, device=device), torch.arange(W, device=device), indexing='ij')
        grid_y = (grid_y - (H // 2)).float().view(1, 1, H, W)
        grid_x = (grid_x - (W // 2)).float().view(1, 1, H, W)
        
        # 计算高斯分布 Mask。相比硬矩形 Mask，平滑过渡能彻底消除 IFFT 后的振铃效应(水波纹伪影)
        mask = torch.exp(-0.5 * ((grid_y / sigma_y)**2 + (grid_x / sigma_x)**2)) # B, 1, H, W

        fft_x = torch.fft.fft2(x, norm='forward', dim=(-2,-1))
        fft_x = self.shift(fft_x)
        
        # 软分离高低频分量
        fft_low = fft_x * mask
        fft_high = fft_x * (1.0 - mask)

        # IFFT 变换回空间域
        low = torch.abs(torch.fft.ifft2(self.unshift(fft_low), norm='forward', dim=(-2,-1)))
        high = torch.abs(torch.fft.ifft2(self.unshift(fft_high), norm='forward', dim=(-2,-1)))

        return high, low

##########################################################################
## Gated Skip Connection (语义门控跳跃连接)
class GatedSkipConnection(nn.Module):
    # 相比于暴力的 torch.cat，引入了深层语义门控。
    # 用深层(Decoder)特征生成 0~1 的权重，过滤浅层(Encoder)传来的原始噪声。
    def __init__(self, dec_dim, enc_dim):
        super(GatedSkipConnection, self).__init__()
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dec_dim, enc_dim, 1, bias=False),
            nn.Sigmoid()
        )
    def forward(self, dec_feat, enc_feat):
        # 使得跳跃连接具有“防噪”能力，增加极小参数量换取巨大鲁棒性提升。
        gate_weight = self.gate(dec_feat)
        gated_enc = enc_feat * gate_weight
        return torch.cat([dec_feat, gated_enc], dim=1)

##########################################################################
## Degradation Prior Extractor (退化先验提取器)
class DegPriorExtractor(nn.Module):
    # 显式提取图像退化身份 (如“雾气浓”、“雨痕多”)
    def __init__(self, in_c=3, out_dim=64):
        super(DegPriorExtractor, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, 16, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(16, out_dim, 3, stride=2, padding=1),
            nn.AdaptiveAvgPool2d(1) # 输出压缩为一个描述全局退化的向量
        )
    def forward(self, x):
        return self.net(x) # B, out_dim, 1, 1

##########################################################################
##---------- AdaIR (Upgraded 最终网络组装) -----------------------

class AdaIR(nn.Module):
    def __init__(self, 
        inp_channels=3, 
        out_channels=3, 
        dim = 48,
        num_blocks = [4,6,6,8], 
        num_refinement_blocks = 4,
        heads = [1,2,4,8],
        ffn_expansion_factor = 2.66,
        bias = False,
        LayerNorm_type = 'WithBias', 
        decoder = True,
    ):
        super(AdaIR, self).__init__()
        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)        
        self.decoder = decoder
        
        # 1. 挂载轻量级退化先验提取器
        self.deg_dim = 64
        self.deg_extractor = DegPriorExtractor(in_c=inp_channels, out_dim=self.deg_dim)
        
        # 初始化频域操作模块，传入 deg_dim 确保通道对齐
        if self.decoder:
            self.fre1 = FreModule(dim*2**3, num_heads=heads[2], bias=bias, deg_dim=self.deg_dim)
            self.fre2 = FreModule(dim*2**2, num_heads=heads[2], bias=bias, deg_dim=self.deg_dim)
            self.fre3 = FreModule(dim*2**1, num_heads=heads[2], bias=bias, deg_dim=self.deg_dim)            

        # 2. 编码器构建 (非对称注意力分配：浅层用 channel，深层用 window)
        # Level 1 (分辨率最高): 强依赖 Channel Attention 矫正全局光照/雾气
        self.encoder_level1 = nn.Sequential(*[TransformerBlock(dim=dim, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type, attn_type='channel') for i in range(num_blocks[0])])
        self.down1_2 = Downsample(dim) 

        # Level 2
        self.encoder_level2 = nn.Sequential(*[TransformerBlock(dim=int(dim*2**1), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type, attn_type='channel') for i in range(num_blocks[1])])
        self.down2_3 = Downsample(int(dim*2**1)) 

        # Level 3: 分辨率已降低，切换为 Window Attention 关注高层语义空间的局部依赖关系
        self.encoder_level3 = nn.Sequential(*[TransformerBlock(dim=int(dim*2**2), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type, attn_type='window') for i in range(num_blocks[2])])
        self.down3_4 = Downsample(int(dim*2**2)) 
        
        # Level 4 (Latent): 全使用 Window Attention，极大节省显存
        self.latent = nn.Sequential(*[TransformerBlock(dim=int(dim*2**3), num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type, attn_type='window') for i in range(num_blocks[3])])
        
        self.up4_3 = Upsample(int(dim*2**3)) 
        
        # 3. 解码器构建 (挂载 Gated Skip Connections)
        self.skip3 = GatedSkipConnection(dec_dim=int(dim*2**2), enc_dim=int(dim*2**2))
        self.reduce_chan_level3 = nn.Conv2d(int(dim*2**2)*2, int(dim*2**2), kernel_size=1, bias=bias)

        self.decoder_level3 = nn.Sequential(*[TransformerBlock(dim=int(dim*2**2), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type, attn_type='window') for i in range(num_blocks[2])])
        self.up3_2 = Upsample(int(dim*2**2)) 
        
        self.skip2 = GatedSkipConnection(dec_dim=int(dim*2**1), enc_dim=int(dim*2**1))
        self.reduce_chan_level2 = nn.Conv2d(int(dim*2**1)*2, int(dim*2**1), kernel_size=1, bias=bias)
        
        self.decoder_level2 = nn.Sequential(*[TransformerBlock(dim=int(dim*2**1), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type, attn_type='channel') for i in range(num_blocks[1])])
        self.up2_1 = Upsample(int(dim*2**1)) 
        
        self.skip1 = GatedSkipConnection(dec_dim=int(dim), enc_dim=int(dim))

        self.decoder_level1 = nn.Sequential(*[TransformerBlock(dim=int(dim*2**1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type, attn_type='channel') for i in range(num_blocks[0])])
        self.refinement = nn.Sequential(*[TransformerBlock(dim=int(dim*2**1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type, attn_type='channel') for i in range(num_refinement_blocks)])
        
        self.output = nn.Conv2d(int(dim*2**1), out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, inp_img, noise_emb=None):
        
        # 1. 提取退化先验 (B, 64, 1, 1)，赋予网络对混合任务的感知力
        deg_emb = self.deg_extractor(inp_img)

        inp_enc_level1 = self.patch_embed(inp_img)
        out_enc_level1 = self.encoder_level1(inp_enc_level1)
        
        inp_enc_level2 = self.down1_2(out_enc_level1)
        out_enc_level2 = self.encoder_level2(inp_enc_level2)

        inp_enc_level3 = self.down2_3(out_enc_level2)
        out_enc_level3 = self.encoder_level3(inp_enc_level3) 

        inp_enc_level4 = self.down3_4(out_enc_level3)        
        latent = self.latent(inp_enc_level4) 

        # 2. 解码与频域挖掘融合
        if self.decoder:
            latent = self.fre1(inp_img, latent, deg_emb)
      
        inp_dec_level3 = self.up4_3(latent)

        # 3. 语义门控跳跃连接：用 Latent 的深层语义，过滤 Encoder L3 的脏特征
        inp_dec_level3 = self.skip3(inp_dec_level3, out_enc_level3)
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)

        out_dec_level3 = self.decoder_level3(inp_dec_level3) 

        if self.decoder:
            out_dec_level3 = self.fre2(inp_img, out_dec_level3, deg_emb)

        inp_dec_level2 = self.up3_2(out_dec_level3)
        
        # 再次执行语义过滤
        inp_dec_level2 = self.skip2(inp_dec_level2, out_enc_level2)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)

        out_dec_level2 = self.decoder_level2(inp_dec_level2)

        if self.decoder:
            out_dec_level2 = self.fre3(inp_img, out_dec_level2, deg_emb)

        inp_dec_level1 = self.up2_1(out_dec_level2)
        
        # 最后一层直接拼接（受限于分辨率与最终输出对其的要求，此处不作强制过滤）
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)
        
        out_dec_level1 = self.decoder_level1(inp_dec_level1)
        out_dec_level1 = self.refinement(out_dec_level1)
        
        # 残差学习架构：输出残差图像并加回输入图，生成最终恢复图
        out_dec_level1 = self.output(out_dec_level1) + inp_img

        return out_dec_level1