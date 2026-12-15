import numpy as np
from skimage.morphology import skeletonize, remove_small_objects
from scipy.ndimage import distance_transform_edt


def extract_centerline(mask, min_branch_length=5):
    """
    提取二值掩膜的中心线，并修剪短分支
    参数:
        mask: 二值分割掩膜 (H, W), 0-1或bool
        min_branch_length: 最小分支长度（像素）
    返回:
        centerline: 骨架 (H, W), bool
    """
    # 1. 统一压到 2D
    if mask.ndim == 4:
        mask = mask[0]
    if mask.ndim == 3:
        mask = mask[0]
    if mask.ndim != 2:
        raise ValueError("Only 2D images are currently supported for clDice metric")

    # 确保输入为二值
    # 当 mask 的数据类型不是布尔类型时，mask > 0.5 会逐元素地比较 mask 中的值是否大于 0.5。结果是一个布尔数组，其中大于 0.5 的位置为 True，否则为 False。
    binary = mask > 0.5 if mask.dtype != bool else mask

    # 骨架化（使用Zhang-Suen算法）
    skeleton = skeletonize(binary)

    # 可选：移除小分支（减少噪声影响）
    if min_branch_length > 0:
        skeleton = remove_short_branches(skeleton, min_branch_length)

    return skeleton


def remove_short_branches(skeleton, min_length):
    """ 基于连通域分析修剪短分支 """
    from skimage.measure import label, regionprops

    labeled = label(skeleton)
    props = regionprops(labeled)

    for prop in props:
        if prop.area < min_length:
            # 删除该分支
            coords = prop.coords
            skeleton[coords[:, 0], coords[:, 1]] = 0

    return skeleton
def clDice(pred_mask, gt_mask, epsilon=1e-6):
    """
    计算骨架-区域 clDice，保留 extract_centerline 的骨架清理步骤。
    输入支持 (H, W)、(B, H, W) 或 (B, 1, H, W)，按 >0.5 二值化。
    批次逐样本计算后取平均；双方全空记 1，仅一方为空记 0。
    清理后缺失骨架的非空样本记 0。epsilon 仅用于防止除零。
    """
    masks = []
    for mask in (pred_mask, gt_mask):
        mask = np.asarray(mask)
        if mask.ndim == 4 and mask.shape[1] == 1:
            mask = mask[:, 0]
        if mask.ndim == 2:
            mask = mask[None, ...]
        if mask.ndim != 3 or mask.size == 0:
            raise ValueError("clDice expects nonempty (H,W), (B,H,W) or (B,1,H,W) arrays")
        masks.append(mask > 0.5)
    pred_mask, gt_mask = masks
    if pred_mask.shape != gt_mask.shape:
        raise ValueError("Prediction and target shapes must match for clDice")

    if len(pred_mask) > 1:
        return float(np.mean([clDice(p, g, epsilon) for p, g in zip(pred_mask, gt_mask)]))
    pred_mask, gt_mask = pred_mask[0], gt_mask[0]
    if not pred_mask.any() or not gt_mask.any():
        return float(not pred_mask.any() and not gt_mask.any())

    # 提取中心线
    pred_centerline = extract_centerline(pred_mask)
    gt_centerline = extract_centerline(gt_mask)

    # 预测骨架落在真实区域内的比例，以及真实骨架落在预测区域内的比例
    tprec = np.sum(pred_centerline & gt_mask) / max(np.sum(pred_centerline), epsilon)
    tsens = np.sum(gt_centerline & pred_mask) / max(np.sum(gt_centerline), epsilon)
    return float(2 * tprec * tsens / max(tprec + tsens, epsilon))
