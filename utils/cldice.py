import numpy as np
from skimage.morphology import skeletonize


def extract_centerline(mask, min_branch_length=5):
    """Extract the centerline of a binary mask and prune short branches."""
    if mask.ndim == 4:
        mask = mask[0]
    if mask.ndim == 3:
        mask = mask[0]
    if mask.ndim != 2:
        raise ValueError("Only 2D images are currently supported for clDice metric")

    binary = mask > 0.5 if mask.dtype != bool else mask

    skeleton = skeletonize(binary)

    if min_branch_length > 0:
        skeleton = remove_short_branches(skeleton, min_branch_length)

    return skeleton


def remove_short_branches(skeleton, min_length):
    """Remove short branches by connected-component analysis."""
    from skimage.measure import label, regionprops

    labeled = label(skeleton)
    props = regionprops(labeled)

    for prop in props:
        if prop.area < min_length:
            coords = prop.coords
            skeleton[coords[:, 0], coords[:, 1]] = 0

    return skeleton
def clDice(pred_mask, gt_mask, epsilon=1e-6):
    """Skeleton-region clDice after centerline cleanup."""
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

    pred_centerline = extract_centerline(pred_mask)
    gt_centerline = extract_centerline(gt_mask)

    tprec = np.sum(pred_centerline & gt_mask) / max(np.sum(pred_centerline), epsilon)
    tsens = np.sum(gt_centerline & pred_mask) / max(np.sum(gt_centerline), epsilon)
    return float(2 * tprec * tsens / max(tprec + tsens, epsilon))
