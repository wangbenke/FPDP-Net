import torch
import torch.nn as nn
from einops import rearrange
from .vit import ViT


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
        # Derive the spatial grid from the token sequence so that the encoder
        # works for any square input size, not only 64 x 64 patches.
        side = int(round(x.shape[1] ** 0.5))
        assert side * side == x.shape[1], "ViT output must form a square grid"
        x = rearrange(x, "b (x y) c -> b c x y", x=side, y=side)
        x = self.conv2(x)
        x = self.norm2(x)
        x = self.relu(x)
        return x, x1, x2, x3


class Decoder(nn.Module):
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
# 2. FPDP-Net modules: prior encoder and cross-gated fusion (CGF)
# ==========================================
class PriorEncoder(nn.Module):
    """Prior branch that encodes the Frangi prior (convolutional, no ViT)."""

    def __init__(self, in_channels=1, out_channels=128):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=7, stride=2, padding=3, bias=False)
        self.norm1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.encoder1 = EncoderBottleneck(out_channels, out_channels * 2, stride=2)
        self.encoder2 = EncoderBottleneck(out_channels * 2, out_channels * 4, stride=2)
        self.encoder3 = EncoderBottleneck(out_channels * 4, out_channels * 8, stride=2)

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


class CrossGateFusion(nn.Module):
    """Cross-gated fusion (CGF) module, Sec. III-D of the paper.

    Two independent convolutional mappings generate the cross-gating maps
        A_m = sigmoid(Phi_m(F_m)),   A_p = sigmoid(Phi_p(F_p)),
    where Phi_m and Phi_p share the same structure: 1x1 conv -> BN -> ReLU,
    5x5 conv -> BN -> ReLU, and a final 1x1 conv producing one channel.
    The cross-gated features are fused by a 3x3 convolution
        F_o = F_3x3(concat(A_p * F_m, A_m * F_p)).
    """

    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(channels // reduction, 8)

        def _gate():
            return nn.Sequential(
                nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
                nn.BatchNorm2d(hidden),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden, hidden, kernel_size=5, padding=2, bias=False),
                nn.BatchNorm2d(hidden),
                nn.ReLU(inplace=True),
                nn.Conv2d(hidden, 1, kernel_size=1),
                nn.Sigmoid(),
            )

        self.phi_main = _gate()
        self.phi_prior = _gate()
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, feat_main, feat_prior):
        a_main = self.phi_main(feat_main)
        a_prior = self.phi_prior(feat_prior)
        gated_main = a_prior * feat_main
        gated_prior = a_main * feat_prior
        fused = torch.cat([gated_main, gated_prior], dim=1)
        return self.fuse_conv(fused)


class ConcatFusion(nn.Module):
    """Channel-concatenation fusion baseline (CAT ablation)."""
    def __init__(self, channels):
        super().__init__()
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, feat_main, feat_prior):
        concat_feat = torch.cat([feat_main, feat_prior], dim=1)
        fused = self.fusion_conv(concat_feat)
        return fused
# ==========================================
# 3. FPDP-Net dual-branch architecture
# ==========================================
class TCANet(nn.Module):
    def __init__(self,
                 img_dim=256,
                 in_channels=2,
                 out_channels=128,
                 head_num=8,
                 mlp_dim=512,
                 block_num=8,
                 patch_dim=16,
                 num_classes=2,
                 fusion='cgf'):
        super(TCANet, self).__init__()

        self.main_encoder = Encoder(img_dim, 1, out_channels, head_num, mlp_dim, block_num, patch_dim)

        self.prior_encoder = PriorEncoder(1, out_channels)

        assert fusion in ('cgf', 'cat'), "fusion must be 'cgf' or 'cat'"
        fusion_cls = ConcatFusion if fusion == 'cat' else CrossGateFusion
        self.fuse1 = fusion_cls(out_channels)
        self.fuse2 = fusion_cls(out_channels * 2)
        self.fuse3 = fusion_cls(out_channels * 4)
        self.fuse_bottom = fusion_cls(512)

        self.decoder = Decoder(out_channels, num_classes)

    def forward(self, x):
        x_raw = x[:, 0:1, :, :]
        x_frangi = x[:, 1:2, :, :]

        main_bottom, m1, m2, m3 = self.main_encoder(x_raw)
        prior_bottom, p1, p2, p3 = self.prior_encoder(x_frangi)

        skip1 = self.fuse1(m1, p1)
        skip2 = self.fuse2(m2, p2)
        skip3 = self.fuse3(m3, p3)
        encoded_features = self.fuse_bottom(main_bottom, prior_bottom)

        logits = self.decoder(encoded_features, skip1, skip2, skip3)
        return logits