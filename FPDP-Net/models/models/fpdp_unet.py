import torch
import torch.nn as nn
from einops import rearrange
from models.d2.vit import ViT


# ==========================================
# 1. 基础组件 (保留你的原版代码完全不变)
# ==========================================
class EncoderBottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, base_width=64):
        super().__init__()
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        width = int(out_channels * (base_width / 64))
        self.conv1 = nn.Conv2d(in_channels, width, kernel_size=1, stride=1, bias=False)
        self.norm1 = nn.BatchNorm2d(width)
        self.conv2 = nn.Conv2d(width, width, kernel_size=3, stride=2, groups=1, padding=1, dilation=1, bias=False)
        self.norm2 = nn.BatchNorm2d(width)
        self.conv3 = nn.Conv2d(width, out_channels, kernel_size=1, stride=1, bias=False)
        self.norm3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x_down = self.downsample(x)
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.relu(x)
        x = self.conv3(x)
        x = self.norm3(x)
        x = x + x_down
        x = self.relu(x)
        return x


class DecoderBottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, scale_factor=2):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=scale_factor, mode='bilinear', align_corners=True)
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, x_concat=None):
        x = self.upsample(x)
        if x_concat is not None:
            x = torch.cat([x_concat, x], dim=1)
        x = self.layer(x)
        return x


class Encoder(nn.Module):
    # 原版主编码器
    def __init__(self, img_dim, in_channels, out_channels, head_num, mlp_dim, block_num, patch_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=7, stride=2, padding=3, bias=False)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.encoder1 = EncoderBottleneck(out_channels, out_channels * 2, stride=2)
        self.encoder2 = EncoderBottleneck(out_channels * 2, out_channels * 4, stride=2)
        self.encoder3 = EncoderBottleneck(out_channels * 4, out_channels * 8, stride=2)
        self.vit_img_dim = img_dim // patch_dim
        self.vit = ViT(self.vit_img_dim, out_channels * 8, out_channels * 8,
                       head_num, mlp_dim, block_num, patch_dim=1, classification=False)
        self.conv2 = nn.Conv2d(out_channels * 8, 512, kernel_size=3, stride=1, padding=1)
        self.norm2 = nn.BatchNorm2d(512)

    def forward(self, x):
        x = self.conv1(x)
        x = self.norm1(x)
        x1 = self.relu(x)
        x2 = self.encoder1(x1)
        x3 = self.encoder2(x2)
        x = self.encoder3(x3)
        x = self.vit(x)
        x = rearrange(x, "b (x y) c -> b c x y", x=4, y=4)
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.relu(x)
        return x, x1, x2, x3


class Decoder(nn.Module):
    # 原版解码器
    def __init__(self, out_channels, num_classes):
        super().__init__()
        self.decoder1 = DecoderBottleneck(out_channels * 8, out_channels * 2)
        self.decoder2 = DecoderBottleneck(out_channels * 4, out_channels)
        self.decoder3 = DecoderBottleneck(out_channels * 2, int(out_channels * 1 / 2))
        self.decoder4 = DecoderBottleneck(int(out_channels * 1 / 2), int(out_channels * 1 / 8))
        self.conv1 = nn.Conv2d(int(out_channels * 1 / 8), num_classes, kernel_size=1)

    def forward(self, x, x1, x2, x3):
        x = self.decoder1(x, x3)
        x = self.decoder2(x, x2)
        x = self.decoder3(x, x1)
        x = self.decoder4(x)
        x = self.conv1(x)
        return x


# ==========================================
# 🔥 2. TCA-Net 专属新增模块 (论文创新点)
# ==========================================
class PriorEncoder(nn.Module):
    """提取 Frangi 特征的拓扑引导支路 (无需 ViT，更轻量)"""

    def __init__(self, in_channels=1, out_channels=128):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=7, stride=2, padding=3, bias=False)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        # 保持与主干一致的降采样率，完美对齐特征图尺寸
        self.encoder1 = EncoderBottleneck(out_channels, out_channels * 2, stride=2)
        self.encoder2 = EncoderBottleneck(out_channels * 2, out_channels * 4, stride=2)
        self.encoder3 = EncoderBottleneck(out_channels * 4, out_channels * 8, stride=2)

        # 匹配主分支 ViT 后的维度压缩
        self.conv2 = nn.Conv2d(out_channels * 8, 512, kernel_size=3, stride=1, padding=1)
        self.norm2 = nn.BatchNorm2d(512)

    def forward(self, x):
        x = self.conv1(x)
        x = self.norm1(x)
        p1 = self.relu(x)

        p2 = self.encoder1(p1)
        p3 = self.encoder2(p2)
        x_bottom = self.encoder3(p3)

        p_bottom = self.conv2(x_bottom)
        p_bottom = self.norm2(p_bottom)
        p_bottom = self.relu(p_bottom)

        return p_bottom, p1, p2, p3


class SpatialAttentionFusion(nn.Module):
    """空间注意力特征融合模块 (SAF)"""

    def __init__(self, channels):
        super().__init__()
        # 利用先验分支生成空间注意力 Map
        self.attention_gen = nn.Sequential(
            nn.Conv2d(channels, channels // 4, kernel_size=1),
            nn.BatchNorm2d(channels // 4),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, 1, kernel_size=1),
            nn.Sigmoid()  # 将值映射到 0~1 之间
        )
        # 融合后的特征降维
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, feat_main, feat_prior):
        # 1. 提取先验拓扑注意力
        attn_map = self.attention_gen(feat_prior)
        # 2. 门控主干特征：抑制背景噪声，高亮管状结构
        gated_main = feat_main * attn_map
        # 3. 拼接并融合成单一特征
        fused = self.fusion_conv(torch.cat([gated_main, feat_prior], dim=1))
        return fused

class CGTAFusion(nn.Module):
    """交互式管状注意力特征融合模块 (CGTAF)"""

    def __init__(self, channels):
        super().__init__()

        # 1. 跨分支信息交互压缩 (融合 Main 和 Prior 的上下文)
        self.cross_squeeze = nn.Sequential(
            nn.Conv2d(channels * 2, channels // 2, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels // 2),
            nn.ReLU(inplace=True)
        )

        # 2. 管状空间上下文提取 (核心创新点：使用 5x5 大核深度卷积捕捉血管连续性)
        self.tubular_attention = nn.Sequential(
            # Depthwise 卷积：参数量极小，但感受野大，完美契合连续管状结构的特征捕捉
            nn.Conv2d(channels // 2, channels // 2, kernel_size=5, padding=2, groups=channels // 2, bias=False),
            nn.BatchNorm2d(channels // 2),
            nn.ReLU(inplace=True),
            # 降维生成最终的 1 通道门控权重
            nn.Conv2d(channels // 2, 1, kernel_size=1),
            nn.Sigmoid()
        )

        # 3. 最终特征融合提纯 (加入残差思想，防止特征退化)
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, feat_main, feat_prior):
        # [创新1] 交互式注意力生成：拼接 Main 和 Prior，让语义和几何先验互相校验
        cross_feat = torch.cat([feat_main, feat_prior], dim=1)
        squeezed = self.cross_squeeze(cross_feat)

        # [创新2] 管状感受野提取：生成具有空间连续性约束的 Attention Map
        attn_map = self.tubular_attention(squeezed)

        # [门控] 此时的 attn_map 既有主干的抗噪能力，又有先验的拓扑连通性
        gated_main = feat_main * attn_map

        # [融合] 拼接门控后的特征与原始先验，进行深度提纯
        fused = self.fusion_conv(torch.cat([gated_main, feat_prior], dim=1))

        # [可选项] 引入残差连接，进一步稳定深层网络的梯度 (如果你发现网络难训练，可以加上这行)
        # fused = fused + feat_main

        return fused
class ConcatFusion(nn.Module):
    """基础通道拼接融合模块 (消融实验对照组：Cat + 1x1 Conv)"""
    def __init__(self, channels):
        super().__init__()
        # 拼接后通道数会翻倍 (channels * 2)，使用 1x1 卷积将其降维回原始 channels
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, feat_main, feat_prior):
        # 1. 直接在通道维度进行硬拼接
        concat_feat = torch.cat([feat_main, feat_prior], dim=1)
        # 2. 1x1 卷积进行通道间的信息线性组合与降维
        fused = self.fusion_conv(concat_feat)
        return fused
# ==========================================
# 🔥 3. TCA-Net 双支路主架构
# ==========================================
class TCANet(nn.Module):
    def __init__(self,
                 img_dim=256,
                 in_channels=2,  # 接收 DataLoader 传来的 2 通道数据
                 out_channels=128,
                 head_num=8,
                 mlp_dim=512,
                 block_num=8,
                 patch_dim=16,
                 num_classes=2):
        super(TCANet, self).__init__()

        # 支路 1：原图语义提取 (输入1通道)
        self.main_encoder = Encoder(img_dim, 1, out_channels, head_num, mlp_dim, block_num, patch_dim)

        # 支路 2：Frangi 拓扑提取 (输入1通道)
        self.prior_encoder = PriorEncoder(1, out_channels)

        # 在 4 个尺度上设置融合模块
        self.fuse1 = SpatialAttentionFusion(out_channels)
        self.fuse2 = SpatialAttentionFusion(out_channels * 2)
        self.fuse3 = SpatialAttentionFusion(out_channels * 4)
        self.fuse_bottom = SpatialAttentionFusion(512)

        self.decoder = Decoder(out_channels, num_classes)

    def forward(self, x):
        # 🔥 完美解耦：在模型内部自动拆分，无需修改外部框架
        # 假设输入 x 的 shape 为 [B, 2, 256, 256]
        x_raw = x[:, 0:1, :, :]  # 原图通道
        x_frangi = x[:, 1:2, :, :]  # Frangi 通道

        # 1. 双支路并行编码
        main_bottom, m1, m2, m3 = self.main_encoder(x_raw)
        prior_bottom, p1, p2, p3 = self.prior_encoder(x_frangi)

        # 2. 跨层跳跃连接处的注意力融合
        skip1 = self.fuse1(m1, p1)
        skip2 = self.fuse2(m2, p2)
        skip3 = self.fuse3(m3, p3)
        encoded_features = self.fuse_bottom(main_bottom, prior_bottom)

        # 3. 解码器输出
        logits = self.decoder(encoded_features, skip1, skip2, skip3)
        return logits