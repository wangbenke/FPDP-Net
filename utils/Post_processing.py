import numpy as np
import scipy.ndimage as ndi
from skimage.morphology import skeletonize

def _to_bool(x):
    return x.astype(bool)

def _skeletonize_2d(P_bin):
    P_bool = _to_bool(P_bin)
    return skeletonize(P_bool)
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
    """Collect skeleton endpoints/branch points (degree != 2) and their degrees."""
    is_skel = S.astype(bool)
    H , W = 800,800
    NodeSet = set()
    Degree = dict()
    for pt in zip(*np.where(is_skel)):
        deg = 0
        for nb in _neighbors2d(pt, (H ,W)):
            if is_skel[nb]:
                deg += 1
        Degree[pt] = deg
        if deg != 2 and deg > 0:
            NodeSet.add(pt)
    return NodeSet, Degree

def _trace_edges(S, NodeSet, Degree):
    """Trace edges from skeleton nodes; return paths (coordinate lists) and lengths."""
    is_skel = S.astype(bool)
    shape = S.shape
    edges = []
    visited = set()

    NodeList = list(NodeSet)
    def next_on_path(cur, prev):
        neigh = [nb for nb in _neighbors2d(cur, shape) if is_skel[nb] and nb != prev]
        if len(neigh) == 0:
            return None
        return neigh[0]

    for node in NodeList:
        for nb in [nb for nb in _neighbors2d(node, shape) if is_skel[nb]]:
            edge_key = tuple(sorted([node, nb]))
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
    """Overlap ratio between a path and the original prediction mask."""
    if len(path) == 0:
        return 0.0
    overlap = sum(1 for coord in path if mask[coord[0],coord[1]])
    return overlap / len(path)

def _build_G_clean_from_edges(edges, shape):
    G = np.zeros(shape, dtype=bool)
    for e in edges:
        for coord in e['path']:
            G[coord] = True
    return G

def _largest_connected_component(mask):
    """Keep the largest connected component (2D)."""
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
    r = int(max(1, radius))
    L = 2*r + 1
    y, x = np.ogrid[-r:r+1, -r:r+1]
    mask = x*x + y*y <= radius*radius
    return mask
def postprocess_skeleton_pruning_2d(P, threshold=0.5, L_min=5, overlap_thresh=0.75,
                                  dilation_radius=2, max_iters=1 ,sigma=1):
    """Skeleton pruning postprocess. Returns the refined binary map and the cleaned skeleton."""
    if P is None:
        raise ValueError("P is empty")

    P_arr = np.asarray(P)

    if len(P_arr.shape) != 3:
        raise ValueError("Input image must be 3D. Current shape is: {}".format(P_arr.shape))

    N, H, W = P_arr.shape

    P_refined = np.zeros_like(P_arr, dtype=bool)
    G_clean = np.zeros_like(P_arr, dtype=bool)

    for i in range(N):
        if P_arr[i].dtype == bool or P_arr[i].dtype == np.bool_:
            P_bin = P_arr[i].copy()
        elif P_arr[i].dtype.kind in 'iu':
            if P_arr[i].max() > 1:
                P_bin = (P_arr[i] > 127).astype(bool)
            else:
                P_bin = (P_arr[i] > 0).astype(bool)
        else:
            if P_arr[i].max() <= 1.0:
                P_bin = (P_arr[i] > threshold).astype(bool)
            else:
                P_bin = (P_arr[i] > threshold * 255).astype(bool)

        if not P_bin.any():
            P_refined[i] = P_bin
            G_clean[i] = P_bin.copy()
            continue

        S = _skeletonize_2d(P_bin)
        if not S.any():
            P_refined[i] = P_bin
            G_clean[i] = S
            continue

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

        if len(kept_edges) == 0:
            G_clean[i] = S.copy()
        else:
            G_clean[i] = _build_G_clean_from_edges(kept_edges, (H, W))

        G_clean[i] = _largest_connected_component(G_clean[i])

        footprint = _disk_structure(dilation_radius)
        out = G_clean[i].copy()
        for _ in range(max_iters):
            dil = ndi.binary_dilation(out, structure=footprint)
            new = dil & P_bin
            if np.array_equal(new, out):
                break
            out = new
        # out = gaussian_filter(out.astype(float), sigma=sigma) > 0.5

        P_refined[i] = out

    return P_refined #,G_clean
