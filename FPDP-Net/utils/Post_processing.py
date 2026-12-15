import numpy as np
import scipy.ndimage as ndi
from scipy.ndimage import gaussian_filter
from skimage.morphology import skeletonize
import cv2  # 使用标准 OpenCV
from skimage.morphology import remove_small_objects
from skimage.morphology import medial_axis
import matplotlib.pyplot as plt

# 2D 骨架化的辅助函数（仅针对 2D）
def _to_bool(x):
    return x.astype(bool)

def _skeletonize_2d(P_bin):
    # P_bin 应为布尔数组
    P_bool = _to_bool(P_bin)
    return skeletonize(P_bool)
# 获取pt的相邻坐标
def _neighbors2d(pt, shape):
    coords = list(pt)
    y, x = int(coords[0]), int(coords[1])
    H, W = 800 , 800
    neigh = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W:
                neigh.append((ny, nx))
    return neigh

def _collect_nodes_and_degrees(S):
    """在骨架掩模 S 中找出端点/分支点（degree != 2 的点）以及每个点的度数。"""
    is_skel = S.astype(bool)
    H , W = 800,800
    NodeSet = set() # 端点和分支点的坐标。
    Degree = dict() # 每个点的度数。
    for pt in zip(*np.where(is_skel)): # 遍历骨架掩模中的所有点
        deg = 0
        for nb in _neighbors2d(pt, (H ,W)):
            if is_skel[nb]:
                deg += 1
        Degree[pt] = deg
        if deg != 2 and deg > 0:
            NodeSet.add(pt)
    return NodeSet, Degree

def _trace_edges(S, NodeSet, Degree):
    """从骨架图的节点出发，沿骨架走出边。返回边的路径（坐标序列）与长度。"""
    is_skel = S.astype(bool)
    shape = S.shape
    edges = [] # 用于存储所有边的信息。
    visited = set() # 用于记录已经访问过的边，避免重复处理。

    NodeList = list(NodeSet)
    # cur当前点 ， prev前一个点
    def next_on_path(cur, prev):
        neigh = [nb for nb in _neighbors2d(cur, shape) if is_skel[nb] and nb != prev]
        if len(neigh) == 0:
            return None
        # 通常度为 2 的点只有一个后续点
        return neigh[0]

    for node in NodeList:
        for nb in [nb for nb in _neighbors2d(node, shape) if is_skel[nb]]:
            edge_key = tuple(sorted([node, nb])) # 生成一个表示当前边的键 edge_key，将起点和终点排序后组成一个元组。
            if edge_key in visited:
                continue

            path = [node, nb]
            prev, cur = node, nb
            while True:
                deg_cur = Degree.get(cur, 0)
                if deg_cur != 2:
                    end_node = cur
                    break
                nxt = next_on_path(cur, prev)
                if nxt is None:
                    end_node = cur
                    break
                path.append(nxt)
                prev, cur = cur, nxt

            end_node = end_node
            edge_key = tuple(sorted([node, end_node]))
            if edge_key in visited:
                continue
            visited.add(edge_key)
            edges.append({
                'a': node,
                'b': end_node,
                'path': path.copy(),
                'length': max(0, len(path) - 1)
            })
    return edges

def _path_overlap_with_mask(path, mask):
    """路径与原始预测区域的重叠比例"""
    if len(path) == 0:
        return 0.0
    overlap = sum(1 for coord in path if mask[coord[0],coord[1]]) # overlap 是路径中与预测区域重叠的坐标数量。
    return overlap / len(path)

def _build_G_clean_from_edges(edges, shape):
    G = np.zeros(shape, dtype=bool)
    for e in edges:
        for coord in e['path']:
            G[coord] = True
    return G

def _largest_connected_component(mask):
    """保留最大连通分量（2D）"""
    if not mask.any():
        return mask
    structure = np.ones((3,3), dtype=bool)
    labels, num = ndi.label(mask, structure=structure)
    if num <= 1:
        return mask
    sizes = ndi.sum(mask, labels, index=np.arange(1, num+1))
    max_label = int(np.argmax(sizes)) + 1
    return labels == max_label

def _disk_structure(radius):
    # 简单的 2D圆形 footprint
    r = int(max(1, radius))
    L = 2*r + 1
    y, x = np.ogrid[-r:r+1, -r:r+1]
    mask = x*x + y*y <= radius*radius
    return mask
def postprocess_skeleton_pruning_2d(P, threshold=0.5, L_min=5, overlap_thresh=0.75,
                                  dilation_radius=2, max_iters=1 ,sigma=1):
    """
    2D skeleton pruning postprocess.
    Returns P_refined (二值图) and G_clean (骨架布尔掩模)
    输入:
      P: 输入图像，可能是灰度图、二值图或概率图，形状为 (N, H, W)
      threshold: 将 P 转为二值时的阈值（0~1，若输入为 [0,1] 的浮点数；若为 0~255，请按需要调整）
      L_min: 边的最小长度（像素）
      overlap_thresh: 重叠阈值，低于此值的边视为伪影
      dilation_radius: 回填管状扩张半径
      max_iters: 回填膨胀的最大迭代次数
    输出:
      P_refined: 回填后的二值图（管状分割，保留在 P 的区域内），形状为 (N, H, W)
      G_clean: 清理后的骨架掩模（布尔型），形状为 (N, H, W)
    """
    if P is None:
        raise ValueError("P 为空")

    P_arr = np.asarray(P)

    # 确保输入图像是三维的
    if len(P_arr.shape) != 3:
        raise ValueError("Input image must be 3D. Current shape is: {}".format(P_arr.shape))

    N, H, W = P_arr.shape

    # 初始化输出数组
    P_refined = np.zeros_like(P_arr, dtype=bool)
    G_clean = np.zeros_like(P_arr, dtype=bool)

    # 逐张处理每张图像
    for i in range(N):
        # 将当前图像转为二值图（P_bin）
        if P_arr[i].dtype == bool or P_arr[i].dtype == np.bool_:
            P_bin = P_arr[i].copy()
        elif P_arr[i].dtype.kind in 'iu':  # 整数类型
            if P_arr[i].max() > 1:
                P_bin = (P_arr[i] > 127).astype(bool)
            else:
                P_bin = (P_arr[i] > 0).astype(bool)
        else:
            # 浮点数，可能在 [0,1] 或 [0,255]
            if P_arr[i].max() <= 1.0:
                P_bin = (P_arr[i] > threshold).astype(bool)
            else:
                P_bin = (P_arr[i] > threshold * 255).astype(bool)

        if not P_bin.any():
            P_refined[i] = P_bin
            G_clean[i] = P_bin.copy()
            continue

        # 2) 骨架化（2D）
        S = _skeletonize_2d(P_bin)
        if not S.any():
            P_refined[i] = P_bin
            G_clean[i] = S
            continue

        # 3) 将骨架转成图并提取边
        NodeSet, Degree = _collect_nodes_and_degrees(S)
        edges_all = _trace_edges(S, NodeSet, Degree)

        kept_edges = []
        for e in edges_all:
            length = e['length']
            if length < L_min:
                continue
            overlap = _path_overlap_with_mask(e['path'], P_bin)
            # print(f"Edge from {e['a']} to {e['b']} has overlap ratio: {overlap}")
            if overlap < overlap_thresh:
                continue
            kept_edges.append(e)

        # 5) 组建 G_clean
        if len(kept_edges) == 0:
            G_clean[i] = S.copy()
        else:
            G_clean[i] = _build_G_clean_from_edges(kept_edges, (H, W))

        # 6) 仅保留最大连通分量（主干）
        G_clean[i] = _largest_connected_component(G_clean[i])

        # 7) 在 P_bin 上管状回填（简单膨胀）
        footprint = _disk_structure(dilation_radius)
        out = G_clean[i].copy()
        for _ in range(max_iters):
            dil = ndi.binary_dilation(out, structure=footprint)
            new = dil & P_bin
            if np.array_equal(new, out):
                break
            out = new
        # 高斯滤波
        # out = gaussian_filter(out.astype(float), sigma=sigma) > 0.5

        P_refined[i] = out

    return P_refined #,G_clean

# def show(img, win_name='image', delay=0):
#     cv2.imshow(win_name, img)
#     if delay == 0:
#         cv2.waitKey(0)
#     else:
#         cv2.waitKey(delay)
#
# def main():
#     image_path = 'E:/DLmodel/DDPM/pytorchDDPM/denoising_diffusion_pytorch/output_generated.png'
#
#     # 1) 读取图像，转换为灰度并阈值，得到二值图
#     image = cv2.imread(image_path)
#     if image is None:
#         print("Cannot read image at", image_path)
#         return
#
#     gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
#     _, image_binary = cv2.threshold(gray, 37, 255, cv2.THRESH_BINARY)
#
#     # 2) 运行后处理
#     P_refined, G_clean = postprocess_skeleton_pruning_2d(
#         image_binary,
#         threshold=0.5,
#         L_min=0.5,
#         overlap_thresh=0.55,
#         dilation_radius=2,
#         max_iters=5
#     )
#
#     # 3) 可视化
#     G_clean_disp = (G_clean.astype(np.uint8) * 255)
#     P_refined_disp = (P_refined.astype(np.uint8) * 255)
#
#     cv2.imshow('Original', image)
#     cv2.imshow('G_clean', G_clean_disp)
#     cv2.imshow('P_refined', P_refined_disp)
#
#     cv2.waitKey(0)
#
# if __name__ == '__main__':
#     main()