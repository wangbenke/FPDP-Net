
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch import Tensor
from scipy.ndimage import distance_transform_edt


# ========================================== #
# Part 1: 核心基础支撑函数 (CE 与 Dice 的底层)
# ========================================== #

def sum_tensor(inp, axes, keepdim=False):
    axes = np.unique(axes).astype(int)
    if keepdim:
        for ax in axes:
            inp = inp.sum(int(ax), keepdim=True)
    else:
        for ax in sorted(axes, reverse=True):
            inp = inp.sum(int(ax))
    return inp


def get_tp_fp_fn_tn(net_output, gt, axes=None, mask=None, square=False):
    if axes is None:
        axes = tuple(range(2, len(net_output.size())))

    shp_x = net_output.shape
    shp_y = gt.shape

    with torch.no_grad():
        if len(shp_x) != len(shp_y):
            gt = gt.view((shp_y[0], 1, *shp_y[1:]))

        if all([i == j for i, j in zip(net_output.shape, gt.shape)]):
            y_onehot = gt
        else:
            gt = gt.long()
            y_onehot = torch.zeros(shp_x, device=net_output.device)
            y_onehot.scatter_(1, gt, 1)

    tp = net_output * y_onehot
    fp = net_output * (1 - y_onehot)
    fn = (1 - net_output) * y_onehot
    tn = (1 - net_output) * (1 - y_onehot)

    if mask is not None:
        tp = torch.stack(tuple(x_i * mask[:, 0] for x_i in torch.unbind(tp, dim=1)), dim=1)
        fp = torch.stack(tuple(x_i * mask[:, 0] for x_i in torch.unbind(fp, dim=1)), dim=1)
        fn = torch.stack(tuple(x_i * mask[:, 0] for x_i in torch.unbind(fn, dim=1)), dim=1)
        tn = torch.stack(tuple(x_i * mask[:, 0] for x_i in torch.unbind(tn, dim=1)), dim=1)

    if square:
        tp = tp ** 2
        fp = fp ** 2
        fn = fn ** 2
        tn = tn ** 2

    if len(axes) > 0:
        tp = sum_tensor(tp, axes, keepdim=False)
        fp = sum_tensor(fp, axes, keepdim=False)
        fn = sum_tensor(fn, axes, keepdim=False)
        tn = sum_tensor(tn, axes, keepdim=False)

    return tp, fp, fn, tn


class RobustCrossEntropyLoss(nn.CrossEntropyLoss):
    """
    兼容层：处理 target tensor 为 float 且多出一个通道维度的情况
    """

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        if len(target.shape) == len(input.shape):
            assert target.shape[1] == 1
            target = target[:, 0]
        return super().forward(input, target.long())


class SoftDiceLoss(nn.Module):
    def __init__(self, apply_nonlin=None, batch_dice=True, do_bg=False, smooth=1e-5):
        super(SoftDiceLoss, self).__init__()
        self.do_bg = do_bg
        self.batch_dice = batch_dice
        self.apply_nonlin = apply_nonlin
        self.smooth = smooth

    def forward(self, pred, y, loss_mask=None):
        assert pred.shape == y.shape, f"x and y must have the same shape, but got {pred.shape} and {y.shape}"
        shp_x = pred.shape

        if self.batch_dice:
            axes = [0] + list(range(2, len(shp_x)))
        else:
            axes = list(range(2, len(shp_x)))

        if self.apply_nonlin is not None:
            pred = self.apply_nonlin(pred)

        tp, fp, fn, _ = get_tp_fp_fn_tn(pred, y, axes, loss_mask, False)
        nominator = 2 * tp + self.smooth
        denominator = 2 * tp + fp + fn + self.smooth

        dc = nominator / (denominator + 1e-8)

        if not self.do_bg and dc.numel() > 1:
            if self.batch_dice:
                dc = dc[1:]
            else:
                dc = dc[:, 1:]
        dc = dc.mean()

        return 1 - dc


# ========================================== #
# Part 2: L_BGT 的底层支撑 (距离变换与可微骨架)
# ========================================== #

def compute_edts_batch(mask_np):
    """
    计算外部欧氏距离场 (EDT)。前景(血管)处距离为0，背景处为到最近前景的距离。
    """
    res = np.zeros_like(mask_np, dtype=np.float32)
    for b in range(mask_np.shape[0]):
        for c in range(mask_np.shape[1]):
            if mask_np[b, c].sum() == 0:
                res[b, c] = 100.0
                continue
            inv_mask = 1.0 - mask_np[b, c]
            res[b, c] = distance_transform_edt(inv_mask)
    return res


def soft_erode(img):
    p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
    return torch.min(p1, p2)


def soft_dilate(img):
    return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))


def soft_open(img):
    return soft_dilate(soft_erode(img))


def soft_skeletonize(img, iters=10):
    """
    提取连续可微的软拓扑骨架
    """
    img1 = soft_erode(img)
    skel = F.relu(img - soft_open(img))
    for j in range(iters):
        img = soft_erode(img)
        skel = skel + F.relu(img - soft_open(img))
    return torch.clamp(skel, 0, 1)


# ========================================== #
# Part 3: L_BGT 核心模块与总管类
# ========================================== #

class BGT_Loss(nn.Module):
    def __init__(self, gamma=1.0, skel_iters=10, smooth=1e-5):
        super(BGT_Loss, self).__init__()
        self.gamma = gamma
        self.skel_iters = skel_iters
        self.smooth = smooth

    def forward(self, y_pred, y_true):
        S_P = soft_skeletonize(y_pred, self.skel_iters)
        S_G = soft_skeletonize(y_true, self.skel_iters)

        with torch.no_grad():
            D_G_np = compute_edts_batch(y_true.cpu().numpy())
            D_G = torch.from_numpy(D_G_np).to(y_pred.device)

            y_pred_hard = (y_pred > 0.5).float()
            D_P_np = compute_edts_batch(y_pred_hard.cpu().numpy())
            D_P = torch.from_numpy(D_P_np).to(y_pred.device)

        exp_D_G = torch.exp(-self.gamma * D_G)
        t_prec_num = torch.sum(S_P * exp_D_G)
        t_prec_den = torch.sum(S_P) + self.smooth
        Tprec_BGT = t_prec_num / t_prec_den

        exp_D_P = torch.exp(-self.gamma * D_P)
        t_sens_num = torch.sum(S_G * exp_D_P * (y_pred + self.smooth))
        t_sens_den = torch.sum(S_G) + self.smooth
        Tsens_BGT = t_sens_num / t_sens_den

        L_BGT = 1.0 - (2.0 * Tprec_BGT * Tsens_BGT) / (Tprec_BGT + Tsens_BGT + self.smooth)

        return L_BGT

# ========================================== #
# cbDice 专用支撑函数: 内部管径距离场计算
# ========================================== #
def compute_internal_edts_batch(mask_np):
    """
    计算内部欧氏距离场 (Internal EDT)，用于提取 cbDice 所需的血管管径。
    与 BGT 的外部距离相反，这里前景(血管为1)计算到最近背景(0)的距离，背景处为0。
    """
    res = np.zeros_like(mask_np, dtype=np.float32)
    for b in range(mask_np.shape[0]):
        for c in range(mask_np.shape[1]):
            if mask_np[b, c].sum() == 0:
                continue
            # 直接传入掩码，计算1到0的距离，即内部半径
            res[b, c] = distance_transform_edt(mask_np[b, c])
    return res


class cbDiceLoss(nn.Module):
    def __init__(self, skel_iters=10, smooth=1e-3):
        """
        高稳定性 cbDice Loss (专为消融实验和冷启动设计)
        注意：默认 smooth 从 1e-5 放大到了 1e-3，以抵御 fp16 混合精度下的下溢出。
        """
        super(cbDiceLoss, self).__init__()
        self.skel_iters = skel_iters
        self.smooth = smooth

    def forward(self, y_pred, y_true):
        # 1. 提取连续可微的软拓扑骨架 (梯度主要来源 1)
        S_P = soft_skeletonize(y_pred, self.skel_iters)
        S_G = soft_skeletonize(y_true, self.skel_iters)

        # 2. 距离场计算 (阻断梯度，避免此处产生不稳定反馈)
        with torch.no_grad():
            D_G_np = compute_edts_batch(y_true.cpu().numpy())
            D_G = torch.from_numpy(D_G_np).to(y_pred.device)

            y_pred_hard = (y_pred > 0.5).float()
            D_P_np = compute_edts_batch(y_pred_hard.cpu().numpy())
            D_P = torch.from_numpy(D_P_np).to(y_pred.device)

        # 3. 计算骨架半径
        R_P = S_P * D_P
        R_G = S_G * D_G

        # ==========================================================
        # 核心防爆机制 1：限制 R_max 最小值为 1.0
        # 即使训练初期全图没有预测出任何大于 0.5 的像素，R_max 也不会接近 0，
        # 从而彻底杜绝后续除以 R_max 时产生的 100,000 倍的梯度尖峰。
        # ==========================================================
        R_max_raw = torch.max(torch.max(R_P), torch.max(R_G))
        R_max = torch.clamp(R_max_raw, min=1.0).detach()

        R_P_nonzero = R_P[R_P > 0]
        R_G_nonzero = R_G[R_G > 0]
        R_min_P = torch.min(R_P_nonzero) if R_P_nonzero.numel() > 0 else torch.tensor(0.0, device=y_pred.device)
        R_min_G = torch.min(R_G_nonzero) if R_G_nonzero.numel() > 0 else torch.tensor(0.0, device=y_pred.device)
        R_min = torch.min(R_min_P, R_min_G).detach()

        # 4. 变量归一化 (完全依据原论文公式)
        D_P_N = D_P / R_max
        D_G_N = D_G / R_max
        R_P_N = R_P / R_max
        R_G_N = R_G / R_max

        # 计算逆骨架半径
        I_P_N = ((R_max - R_P + R_min) / R_max) * S_P
        I_G_N = ((R_max - R_G + R_min) / R_max) * S_G

        # 计算加权掩码 (梯度主要来源 2: 乘以 y_pred)
        Q_vp = D_P_N * y_pred
        Q_vl = D_G_N * y_true

        # ==========================================================
        # 核心防爆机制 2：强制钳制 Tprec 和 Tsens 的分母
        # 在网络尚未学会连续结构的初期，S_G 和 S_P 的交集极小，
        # 连乘会导致分母趋近于 0。使用 clamp 将其锁定在安全区间。
        # ==========================================================
        # 5. 广义拓扑精确率 (Tprec)
        t_prec_num = torch.sum(I_P_N * Q_vl)
        t_prec_den_raw = torch.sum(I_P_N * R_P_N * (1.0 - S_G)) + torch.sum(I_P_N * R_G_N)
        t_prec_den = torch.clamp(t_prec_den_raw, min=self.smooth)
        Tprec = t_prec_num / t_prec_den

        # 6. 广义拓扑敏感度 (Tsens)
        t_sens_num = torch.sum(I_G_N * Q_vp)
        t_sens_den_raw = torch.sum(I_G_N * R_G_N * (1.0 - S_P)) + torch.sum(I_G_N * R_P_N)
        t_sens_den = torch.clamp(t_sens_den_raw, min=self.smooth)
        Tsens = t_sens_num / t_sens_den

        # ==========================================================
        # 核心防爆机制 3：最终融合时的分母保护
        # ==========================================================
        L_cbDice = 1.0 - (2.0 * Tprec * Tsens) / torch.clamp(Tprec + Tsens, min=self.smooth)

        return L_cbDice


class DC_CE_and_BGT_loss(nn.Module):
    def __init__(self,
                 ce_kwargs=None,
                 bgt_kwargs=None,
                 soft_dice_kwargs=None,
                 cbDice_kwargs=None,
                 weight_ce=1.0,
                 weight_dice=1.0,
                 weight_bgt=0.5,
                 weight_cbDice=0,
                 ignore_label=None):
        """
        整合了 CE, SoftDice 和全新 BGT Loss 的总损失函数。
        【优化版】：所有字典参数设为可选，安全处理 None 值，避免参数传错。
        """
        super(DC_CE_and_BGT_loss, self).__init__()

        # 1. 智能处理缺省参数 (如果不传，就自动使用默认字典)
        ce_kwargs = ce_kwargs if ce_kwargs is not None else {}
        bgt_kwargs = bgt_kwargs if bgt_kwargs is not None else {'gamma': 1.0, 'skel_iters': 10}
        soft_dice_kwargs = soft_dice_kwargs if soft_dice_kwargs is not None else {'batch_dice': True, 'smooth': 1e-5}
        cbDice_kwargs = cbDice_kwargs if cbDice_kwargs is not None else {'skel_iters': 10, 'smooth': 1e-5}

        if ignore_label is not None:
            ce_kwargs['reduction'] = 'none'

        # 2. 绑定权重
        self.weight_ce = weight_ce
        self.weight_dice = weight_dice
        self.weight_bgt = weight_bgt
        self.weight_cbDice = weight_cbDice
        self.ignore_label = ignore_label

        # 3. 实例化所有子损失函数 (取消注释，保证 forward 能正常调用)
        self.ce = RobustCrossEntropyLoss(**ce_kwargs)
        self.dc = SoftDiceLoss(**soft_dice_kwargs)
        self.cbDice = cbDiceLoss(**cbDice_kwargs)
        self.bgt = BGT_Loss(**bgt_kwargs)

    def forward(self, net_output, target):
        if self.ignore_label is not None:
            assert target.shape[1] == 1, 'not implemented for one hot encoding'
            mask = target != self.ignore_label
            target[~mask] = 0
            mask = mask.float()
        else:
            mask = None

        # 1. CE Loss
        ce_loss = self.ce(net_output, target) if self.weight_ce != 0 else 0
        if self.ignore_label is not None and self.weight_ce != 0:
            ce_loss *= mask[:, 0]
            ce_loss = ce_loss.sum() / mask.sum()

        # 2. 概率图转换 (针对二分类单通道或多通道)
        if net_output.shape[1] == 1:
            net_prob = torch.sigmoid(net_output)
            target_one_hot = target.float()
        else:
            net_prob = F.softmax(net_output, dim=1)
            net_prob = net_prob[:, 1:2, ...]
            target_one_hot = (target == 1).float()

        # 3. Dice Loss
        dc_loss = self.dc(net_prob, target_one_hot, loss_mask=mask) if self.weight_dice != 0 else 0

        # 4. BGT Loss
        bgt_loss = self.bgt(net_prob, target_one_hot) if self.weight_bgt != 0 else 0

        # 5. cbDice Loss
        cbdice_Loss = self.cbDice(net_prob, target_one_hot) if self.weight_cbDice != 0 else 0

        # 6. 聚合总损失
        result = self.weight_ce * ce_loss + self.weight_dice * dc_loss + self.weight_bgt * bgt_loss + self.weight_cbDice * cbdice_Loss
        return result