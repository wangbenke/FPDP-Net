import numpy as np
import cv2
from sklearn.metrics import roc_auc_score
from utils.cldice import clDice

class AverageMeter(object):
    def __init__(self):
        self.val = []

    def update(self, val):
        self.val.append(val)


    @property
    def mean(self):
        return np.round(np.mean(self.val), 4)

    @property
    def std(self):
        return np.round(np.std(self.val), 4)


def to_one_hot(seg, all_seg_labels=None):
    if all_seg_labels is None:
        all_seg_labels = np.unique(seg)
    result = np.zeros((len(all_seg_labels), *seg.shape), dtype=seg.dtype)
    for i, l in enumerate(all_seg_labels):
        result[i][seg == l] = 1
    return result


def get_metrics(predict, target, run_clDice = True, threshold=0.5):

    
    predict_b = np.where(predict >= threshold, 1, 0)
    
    cldice = clDice(predict_b,target) if run_clDice else 0
    predict = predict.flatten()
    predict_b = predict_b.flatten()
    target = target.flatten()
    if max(target) > 1:
        target = to_one_hot(target, all_seg_labels=[1]).flatten()
    tp = (predict_b * target).sum() # 真阳
    tn = ((1 - predict_b) * (1 - target)).sum() # 真阴
    fp = ((1 - target) * predict_b).sum()    # 假阳
    fn = ((1 - predict_b) * target).sum()      # 假阴
    # print(f"tp: {tp}, tn: {tn}, fp: {fp}, fn: {fn}")

    if np.all(target == 0) or np.all(predict == 0):
        auc = 1
    else:
         auc = roc_auc_score(target, predict)
    acc = (tp + tn) / (tp + fp + fn + tn)
    pre = tp / (tp + fp)
    sen = tp / (tp + fn)
    spe = tn / (tn + fp)
    iou = tp / (tp + fp + fn)
    DSC = 2 * pre * sen / (pre + sen + 1e-6)
    #print(f"pre:{pre:.4f},sen:{sen:.4f},DSA: {DSC:.4f}")
    return {
        "DSC": np.round(DSC, 4),
        "Acc": np.round(acc, 4),
        "Sen": np.round(sen, 4),
        "Spe": np.round(spe, 4),
        "IOU": np.round(iou, 4),
        "AUC": np.round(auc, 4),
        "cldice": np.round(cldice, 4)
    }


def get_color(predict, target):
    """
    生成高对比度的彩色分割结果图 (基于 BGR 格式，适配 cv2.imwrite)
    - 正确分割 (TP): 绿色
    - 误分割 (FP): 红色
    - 漏分割 (FN): 蓝色
    """
    # 确保输入是 numpy 数组，并转换为布尔型或 0/1 整数，方便矩阵运算
    predict = np.asarray(predict, dtype=np.uint8)
    target = np.asarray(target, dtype=np.uint8)

    # 向量化计算混淆矩阵，彻底摒弃缓慢的 for 循环
    tp = (predict == 1) & (target == 1)
    fp = (predict == 1) & (target == 0)
    fn = (predict == 0) & (target == 1)
    # tn (True Negative) 是全黑背景，无需额外计算

    H, W = predict.shape
    # 创建纯黑背景的 3 通道画布 (类型需为 uint8 以便 OpenCV 保存)
    img_colour = np.zeros((H, W, 3), dtype=np.uint8)

    # 按照 BGR (Blue, Green, Red) 顺序赋值

    # 1. 正确分割 (TP) -> 纯绿色
    img_colour[tp] = [255, 255, 255]

    # 2. 误分割/过分割 (FP) -> 纯蓝色
    img_colour[fp] = [255, 255, 0]


    # 如果你依然想坚持用纯红色
    img_colour[fn] = [0, 0, 255]

    return img_colour
# 预测图像中血管连通组件的数量与真实图像中血管连通组件数量的比值
import cv2
import numpy as np


def count_connect_component(predict, target, connectivity=8, epsilon=1e-6):
  """计算单张图像的前景血管连通组件比值 VC (C(P_k) / C(G_k))"""
  # 统计连通域
  pre_n, _, _, _ = cv2.connectedComponentsWithStats(
      (predict > 0.5).astype(np.uint8) * 255, connectivity=connectivity
  )
  gt_n, _, _, _ = cv2.connectedComponentsWithStats(
      (target > 0.5).astype(np.uint8) * 255, connectivity=connectivity
  )

  # 减去背景组件 (label 0)
  c_pk = max(0, pre_n - 1)
  c_gk = max(0, gt_n - 1)

  # 计算比值，添加 epsilon 防止真实标签无血管时除零
  return (c_pk + epsilon) / (c_gk + epsilon)