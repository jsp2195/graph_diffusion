import os
import numpy as np
from dataclasses import dataclass
from typing import Dict, Any, List, Optional, Tuple

from sklearn.cluster import KMeans
from sklearn.neighbors import KDTree


# ----------------------------
# Config
# ----------------------------
@dataclass
class Config:
    data_dir: str = "superresdata"

    # Outputs (4 files)
    out_path_combined: str = "superresdata/kmeans_clusters_COMBINED.npz"
    out_path_all: str = "superresdata/kmeans_clusters_ALL.npz"
    out_path_large: str = "superresdata/kmeans_clusters_LARGE.npz"
    out_path_small: str = "superresdata/kmeans_clusters_SMALL.npz"

    # Large/small rule (hard threshold)
    large_scale_threshold: float = 50.0  # large if scale >= 50

    # KMeans on ALL particles (used only if use_radius_sampling=False)
    k_clusters: int = 200
    kmeans_seed: int = 12345

    # Run multiple KMeans passes; duplicates imply multiple distinct runs
    k_clusters_list: Optional[List[int]] = None  # e.g. [100, 100, 90, 80]

    # ----------------------------
    # Task-aligned sampling (replaces KMeans if enabled)
    # ----------------------------
    use_radius_sampling: bool = True

    # Number of base samples to generate (before augmentation)
    n_samples: int = 20000

    # Sampling mixture: fraction of samples anchored on a random large particle
    frac_coarse_anchored: float = 0.8  # remainder uses void-anchored sampling

    # Crop radius definition (choose ONE style)
    crop_radius_mode: str = "coarse_scaled"  # {"coarse_scaled", "absolute"}

    # If crop_radius_mode == "coarse_scaled"
    crop_radius_beta: float = 8.0  # radius = beta * r_coarse

    # If crop_radius_mode == "absolute"
    crop_radius_abs: float = 200.0  # in same units as centroids

    # For void-anchored: offset scale relative to coarse radius
    void_offset_beta: float = 3.0  # sample point around coarse within beta*r_coarse

    # Quick coarse-envelope rejection (cheap): treat coarse as spheres
    coarse_reject_alpha: float = 1.0  # reject if point is inside alpha * r_large of any large particle

    # Cap attempts to find a valid void anchor
    void_max_tries: int = 20

    # Centering rule: "all" or "large"
    center_mode: str = "all"

    # Minimum sizes to keep a cluster sample
    min_all: int = 5
    min_large: int = 1
    min_small: int = 1

    # Optional caps to limit per-cluster size (None disables)
    max_all: Optional[int] = None
    max_large: Optional[int] = None
    max_small: Optional[int] = None

    # Graph connectivity (within each cluster)
    large_edge_factor: float = 1.5
    small_edge_factor: float = 2.0

    # Train/test split over clusters/samples (split BEFORE augmentation to avoid leakage)
    train_frac: float = 0.9
    split_seed: int = 2026

    # ----------------------------
    # Augmentation controls
    # ----------------------------
    # Total variants per cluster sample (1 = no augmentation, >1 multiplies dataset size)
    n_augs_per_cluster: int = 1

    # Apply random global rotation to the entire cluster (all/larger/small together)
    aug_rotate: bool = True

    # Optional global translation jitter (applied after centering & rotation)
    # In your centered workflow, keep this 0.0 unless you explicitly want off-origin samples.
    aug_translate_sigma: float = 0.0

    # Seed for augmentation randomness (deterministic augmentation)
    aug_seed: int = 777


# ----------------------------
# Quaternion utilities (xyzw)
# ----------------------------
def normalize_quat_xyzw(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    n = np.clip(n, 1e-12, None)
    return q / n

def canonicalize_quat_xyzw(q: np.ndarray) -> np.ndarray:
    # enforce w >= 0 (q and -q represent the same rotation)
    q = q.copy()
    flip = q[..., 3] < 0
    q[flip] *= -1.0
    return q

def quat_mul_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """
    Quaternion multiplication (Hamilton product) for xyzw convention.
    q = q1 ⊗ q2
    q1,q2: (...,4) in (x,y,z,w)
    """
    x1, y1, z1, w1 = np.moveaxis(q1, -1, 0)
    x2, y2, z2, w2 = np.moveaxis(q2, -1, 0)

    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2

    out = np.stack([x, y, z, w], axis=-1)
    return out

def quat_to_rotmat_xyzw(q: np.ndarray) -> np.ndarray:
    """
    Convert unit quaternion xyzw to rotation matrix 3x3.
    q: (4,) xyzw
    """
    x, y, z, w = q
    xx, yy, zz = x*x, y*y, z*z
    xy, xz, yz = x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z

    R = np.array([
        [1 - 2*(yy + zz),     2*(xy - wz),         2*(xz + wy)],
        [2*(xy + wz),         1 - 2*(xx + zz),     2*(yz - wx)],
        [2*(xz - wy),         2*(yz + wx),         1 - 2*(xx + yy)],
    ], dtype=np.float32)
    return R

def random_unit_quat_xyzw(rng: np.random.Generator) -> np.ndarray:
    """
    Uniform random rotation quaternion (xyzw).
    Uses method based on sampling from unit sphere.
    """
    u1 = rng.random()
    u2 = rng.random()
    u3 = rng.random()
    s1 = np.sqrt(1 - u1)
    s2 = np.sqrt(u1)
    theta1 = 2 * np.pi * u2
    theta2 = 2 * np.pi * u3
    x = s1 * np.sin(theta1)
    y = s1 * np.cos(theta1)
    z = s2 * np.sin(theta2)
    w = s2 * np.cos(theta2)
    q = np.array([x, y, z, w], dtype=np.float32)
    q = normalize_quat_xyzw(q)
    q = canonicalize_quat_xyzw(q)
    return q


# ----------------------------
# Subsampling (optional caps)
# ----------------------------
def subsample(idx: np.ndarray, max_n: Optional[int], rng: np.random.Generator) -> np.ndarray:
    if max_n is None or len(idx) <= max_n:
        return idx
    return rng.choice(idx, size=max_n, replace=False)


# ----------------------------
# Deterministic ordering
# ----------------------------
def order_large_then_small_by_scale(
    idx_all_global: np.ndarray,
    scales: np.ndarray,
    is_large_global: np.ndarray
) -> np.ndarray:
    idx_all_global = idx_all_global.astype(np.int64)
    large = idx_all_global[is_large_global[idx_all_global]]
    small = idx_all_global[~is_large_global[idx_all_global]]

    large_sorted = sorted(large.tolist(), key=lambda i: (-float(scales[i]), int(i)))
    small_sorted = sorted(small.tolist(), key=lambda i: (-float(scales[i]), int(i)))

    return np.array(large_sorted + small_sorted, dtype=np.int64)


# ----------------------------
# Graph building inside a cluster
# ----------------------------
def build_edges_radius_sum_scale(pos, scales, idx_subset, factor):
    if len(idx_subset) < 2:
        return []

    idx_subset = idx_subset.astype(np.int64)
    P = pos[idx_subset]
    tree = KDTree(P)

    r_max = float(np.max(scales[idx_subset]))
    query_r = float(factor * (2.0 * r_max))

    # One KDTree call for all nodes
    nbrs = tree.query_radius(P, r=query_r)

    edges = []
    for i_local, nbrs_local in enumerate(nbrs):
        i_g = int(idx_subset[i_local])
        r_i = float(scales[i_g])
        p_i = pos[i_g]

        for j_local in nbrs_local:
            if j_local <= i_local:
                continue
            j_g = int(idx_subset[j_local])

            d = float(np.linalg.norm(p_i - pos[j_g]))
            r_j = float(scales[j_g])

            if d <= float(factor * (r_i + r_j)):
                edges.append((i_g, j_g, d))

    return edges


def build_edges_small_to_nearest_large(
    pos: np.ndarray,
    idx_small: np.ndarray,
    idx_large: np.ndarray
) -> List[Tuple[int, int, float]]:
    if len(idx_small) == 0 or len(idx_large) == 0:
        return []
    idx_small = idx_small.astype(np.int64)
    idx_large = idx_large.astype(np.int64)
    tree = KDTree(pos[idx_large])
    dists, nn = tree.query(pos[idx_small], k=1)
    edges: List[Tuple[int, int, float]] = []
    for i_local, (d, j_local) in enumerate(zip(dists[:, 0], nn[:, 0])):
        i_g = int(idx_small[i_local])
        j_g = int(idx_large[j_local])
        a, b = (i_g, j_g) if i_g < j_g else (j_g, i_g)
        edges.append((a, b, float(d)))
    return edges

def misorientation_angle_from_quats(q1: np.ndarray, q2: np.ndarray) -> float:
    dot = float(np.dot(q1, q2))
    dot = abs(dot)
    dot = np.clip(dot, -1.0, 1.0)
    return 2.0 * float(np.arccos(dot))

def edges_to_dense_matrices(
    idx_all_ordered: np.ndarray,
    edges_global: List[Tuple[int, int, float]],
    quat_local: np.ndarray
) -> Dict[str, np.ndarray]:
    n = len(idx_all_ordered)
    g2l = {int(g): i for i, g in enumerate(idx_all_ordered.tolist())}

    adj = np.zeros((n, n), dtype=np.float32)
    edge_distance = np.zeros((n, n), dtype=np.float32)
    edge_misor = np.zeros((n, n), dtype=np.float32)

    for i_g, j_g, d in edges_global:
        if i_g not in g2l or j_g not in g2l:
            continue
        i = g2l[int(i_g)]
        j = g2l[int(j_g)]
        if i == j:
            continue

        adj[i, j] = 1.0
        adj[j, i] = 1.0
        edge_distance[i, j] = float(d)
        edge_distance[j, i] = float(d)

        mis = misorientation_angle_from_quats(quat_local[i], quat_local[j])
        edge_misor[i, j] = float(mis)
        edge_misor[j, i] = float(mis)

    return {
        "adj_matrix": adj,
        "edge_distance": edge_distance,
        "edge_misorientation": edge_misor,
    }


# ----------------------------
# Build one cluster sample dict (base, centered)
# ----------------------------
def build_cluster_sample(
    cluster_id: int,
    idx_all: np.ndarray,
    idx_large: np.ndarray,
    idx_small: np.ndarray,
    pos: np.ndarray,
    scale: np.ndarray,
    quat: np.ndarray,
    extent: np.ndarray,
    is_large_global: np.ndarray,
    center_mode: str,
    edges_global: List[Tuple[int, int, float]],
) -> Dict[str, Any]:
    if center_mode == "large" and len(idx_large) > 0:
        center = pos[idx_large].mean(axis=0)
    else:
        center = pos[idx_all].mean(axis=0)

    idx_all_ordered = order_large_then_small_by_scale(idx_all, scale, is_large_global)

    pos_centered = (pos[idx_all_ordered] - center[None, :]).astype(np.float32)
    scale_local = scale[idx_all_ordered].astype(np.float32)
    extent_local = extent[idx_all_ordered].astype(np.float32)
    quat_local = quat[idx_all_ordered].astype(np.float32)

    # radius rank
    rank = np.argsort(np.argsort(-scale_local))
    radius_rank = (rank / (len(rank) - 1)).astype(np.float32) if len(rank) > 1 else np.zeros_like(rank, dtype=np.float32)

    all_is_large = is_large_global[idx_all_ordered].astype(np.int8)

    mats = edges_to_dense_matrices(
        idx_all_ordered=idx_all_ordered,
        edges_global=edges_global,
        quat_local=quat_local,
    )

    def layer_payload(idxs_global: np.ndarray) -> Dict[str, Any]:
        idxs_global = idxs_global.astype(np.int64)
        return {
            "ids": idxs_global.astype(np.int64),
            "pos": (pos[idxs_global] - center[None, :]).astype(np.float32),
            "scale": scale[idxs_global].astype(np.float32),
            "extent": extent[idxs_global].astype(np.float32),
            "orient_quat": quat[idxs_global].astype(np.float32),
        }

    sample = {
        "cluster_id": int(cluster_id),
        "center": center.astype(np.float32),

        "cluster_all": {
            "ids": idx_all_ordered.astype(np.int64),
            "pos": pos_centered,
            "scale": scale_local,
            "extent": extent_local,
            "orient_quat": quat_local,
            "is_large": all_is_large,
            "radius_rank": radius_rank,
        },

        "cluster_large": layer_payload(idx_large),
        "cluster_small": layer_payload(idx_small),

        "graph": mats,

        "large_scale_threshold": float(np.nan),
        "center_mode": str(center_mode),
    }
    return sample


# ----------------------------
# Projection for saving 4 datasets
# ----------------------------
def project_sample(sample: Dict[str, Any], mode: str) -> Dict[str, Any]:
    base = {
        "cluster_id": sample["cluster_id"],
        "center": sample["center"],
        "large_scale_threshold": sample.get("large_scale_threshold", np.nan),
        "center_mode": sample.get("center_mode", ""),
        "aug_id": sample.get("aug_id", "base"),
        "aug_quat": sample.get("aug_quat", None),
        "aug_translation": sample.get("aug_translation", None),
    }

    if mode == "combined":
        return sample
    if mode == "all":
        return {**base, "cluster_all": sample["cluster_all"], "graph": sample["graph"]}
    if mode == "large":
        return {**base, "cluster_large": sample["cluster_large"]}
    if mode == "small":
        return {**base, "cluster_small": sample["cluster_small"]}
    raise ValueError(f"Unknown mode: {mode}")


# ----------------------------
# Augmentation (rigid transforms shared across all layers)
# ----------------------------
def apply_rigid_augmentation(sample: Dict[str, Any], qR: np.ndarray, t: np.ndarray, aug_id: str) -> Dict[str, Any]:
    """
    Applies:
      pos' = R pos + t
      q'   = qR ⊗ q
    to cluster_all, cluster_large, cluster_small (all together).
    Graph matrices remain valid (rigid-transform invariance).
    """
    Rm = quat_to_rotmat_xyzw(qR).astype(np.float32)
    t = t.astype(np.float32)

    def rot_pos(P: np.ndarray) -> np.ndarray:
        return (P @ Rm.T) + t[None, :]

    def rot_quat(Q: np.ndarray) -> np.ndarray:
        qR_batch = np.broadcast_to(qR[None, :], Q.shape).astype(np.float32)
        out = quat_mul_xyzw(qR_batch, Q.astype(np.float32))
        out = normalize_quat_xyzw(out)
        out = canonicalize_quat_xyzw(out)
        return out.astype(np.float32)

    out = {k: v for k, v in sample.items()}

    # cluster_all
    out["cluster_all"] = dict(sample["cluster_all"])
    out["cluster_all"]["pos"] = rot_pos(sample["cluster_all"]["pos"])
    out["cluster_all"]["orient_quat"] = rot_quat(sample["cluster_all"]["orient_quat"])

    # large layer
    out["cluster_large"] = dict(sample["cluster_large"])
    out["cluster_large"]["pos"] = rot_pos(sample["cluster_large"]["pos"])
    out["cluster_large"]["orient_quat"] = rot_quat(sample["cluster_large"]["orient_quat"])

    # small layer
    out["cluster_small"] = dict(sample["cluster_small"])
    out["cluster_small"]["pos"] = rot_pos(sample["cluster_small"]["pos"])
    out["cluster_small"]["orient_quat"] = rot_quat(sample["cluster_small"]["orient_quat"])

    # record augmentation metadata
    out["aug_id"] = aug_id
    out["aug_quat"] = qR.astype(np.float32)
    out["aug_translation"] = t.astype(np.float32)

    return out


def augment_partition(samples: List[Dict[str, Any]], cfg: Config, rng: np.random.Generator) -> List[Dict[str, Any]]:
    """
    Expands a partition by cfg.n_augs_per_cluster:
      aug 0: identity
      aug 1..: random rigid transforms (rotation, optional translation)
    """
    if cfg.n_augs_per_cluster <= 1:
        # still tag as base for consistency
        out = []
        for s in samples:
            s2 = dict(s)
            s2["aug_id"] = "base"
            s2["aug_quat"] = np.array([0, 0, 0, 1], dtype=np.float32)
            s2["aug_translation"] = np.zeros(3, dtype=np.float32)
            out.append(s2)
        return out

    expanded: List[Dict[str, Any]] = []
    for s in samples:
        # identity copy
        s0 = dict(s)
        s0["aug_id"] = "aug0_identity"
        s0["aug_quat"] = np.array([0, 0, 0, 1], dtype=np.float32)
        s0["aug_translation"] = np.zeros(3, dtype=np.float32)
        expanded.append(s0)

        for a in range(1, cfg.n_augs_per_cluster):
            if cfg.aug_rotate:
                qR = random_unit_quat_xyzw(rng)
            else:
                qR = np.array([0, 0, 0, 1], dtype=np.float32)

            if cfg.aug_translate_sigma > 0.0:
                t = rng.normal(loc=0.0, scale=cfg.aug_translate_sigma, size=(3,)).astype(np.float32)
            else:
                t = np.zeros(3, dtype=np.float32)

            expanded.append(apply_rigid_augmentation(s, qR=qR, t=t, aug_id=f"aug{a}"))
    return expanded

def particle_count_stats(samples, key):
    """
    samples: list of projected samples
    key: one of {"cluster_all", "cluster_large", "cluster_small"}
    """
    counts = []
    for s in samples:
        if key not in s:
            continue
        counts.append(len(s[key]["pos"]))
    if len(counts) == 0:
        return None, None
    return min(counts), max(counts)

def compute_crop_radius(cfg: Config, r_coarse: float) -> float:
    if cfg.crop_radius_mode == "coarse_scaled":
        return float(cfg.crop_radius_beta * r_coarse)
    if cfg.crop_radius_mode == "absolute":
        return float(cfg.crop_radius_abs)
    raise ValueError(f"Unknown crop_radius_mode: {cfg.crop_radius_mode}")


def radius_crop_indices(tree: KDTree, center: np.ndarray, radius: float) -> np.ndarray:
    idx = tree.query_radius(center[None, :], r=float(radius))[0]
    return np.array(idx, dtype=np.int64)

# ----------------------------
# Main
# ----------------------------
def main(cfg: Config):
    centroids = np.load(os.path.join(cfg.data_dir, "centroids.npy"))   # [N,3]
    scales = np.load(os.path.join(cfg.data_dir, "scales.npy"))         # [N]
    obb = np.load(os.path.join(cfg.data_dir, "obb_quat.npy"))          # [N,7]

    assert centroids.ndim == 2 and centroids.shape[1] == 3
    assert scales.ndim == 1 and scales.shape[0] == centroids.shape[0]
    assert obb.shape[0] == centroids.shape[0] and obb.shape[1] == 7

    quat = canonicalize_quat_xyzw(normalize_quat_xyzw(obb[:, 0:4]))
    extent = obb[:, 4:7]

    N = centroids.shape[0]
    print(f"Loaded N={N} particles from {cfg.data_dir}")

    is_large = scales >= cfg.large_scale_threshold
    print(f"Large (scale >= {cfg.large_scale_threshold}): {int(is_large.sum())} | Small: {int((~is_large).sum())}")

    # Build KDTree once for fast crops
    tree_all = KDTree(centroids)

    idx_large_global = np.where(is_large)[0].astype(np.int64)
    if len(idx_large_global) == 0:
        raise ValueError("No large particles found. large_scale_threshold may be too high.")

    # Optional: KDTree over large only for void rejection
    r_large_max = float(np.max(scales[idx_large_global]))
    tree_large = KDTree(centroids[idx_large_global])

    rng_samples = np.random.default_rng(cfg.kmeans_seed)  # reuse seed for reproducibility
    rng_caps = np.random.default_rng(cfg.split_seed)
    
    if not cfg.use_radius_sampling:
        raise NotImplementedError("KMeans path disabled in this version; set use_radius_sampling=True.")

    samples: List[Dict[str, Any]] = []
    run_specs = []

    print(f"Generating {cfg.n_samples} radius-cropped samples "
          f"(frac_coarse_anchored={cfg.frac_coarse_anchored}, mode={cfg.crop_radius_mode})")

    kept = 0
    attempts = 0
    target = int(cfg.n_samples)

    # Helper: build one sample from idx_all
    def build_one_sample(sample_id: int, idx_all: np.ndarray, anchor_type: str, anchor_id: int) -> Optional[Dict[str, Any]]:
        nonlocal kept

        if len(idx_all) < cfg.min_all:
            return None

        idx_large = idx_all[is_large[idx_all]]
        idx_small = idx_all[~is_large[idx_all]]

        if len(idx_large) < cfg.min_large or len(idx_small) < cfg.min_small:
            return None

        # optional caps
        idx_large2 = subsample(idx_large, cfg.max_large, rng_caps)
        idx_small2 = subsample(idx_small, cfg.max_small, rng_caps)
        idx_all2 = np.unique(np.concatenate([idx_large2, idx_small2]))
        idx_all2.sort()
        idx_all2 = subsample(idx_all2, cfg.max_all, rng_caps)

        idx_large2 = idx_all2[is_large[idx_all2]]
        idx_small2 = idx_all2[~is_large[idx_all2]]

        if len(idx_all2) < cfg.min_all or len(idx_large2) < cfg.min_large or len(idx_small2) < cfg.min_small:
            return None

        # graph
        edges: List[Tuple[int, int, float]] = []
        edges += build_edges_radius_sum_scale(centroids, scales, idx_large2, cfg.large_edge_factor)
        edges += build_edges_radius_sum_scale(centroids, scales, idx_small2, cfg.small_edge_factor)
        edges += build_edges_small_to_nearest_large(centroids, idx_small2, idx_large2)

        # dedupe edges
        edge_map: Dict[Tuple[int, int], float] = {}
        for a, b, d in edges:
            i, j = (a, b) if a < b else (b, a)
            edge_map[(int(i), int(j))] = min(edge_map.get((int(i), int(j)), float("inf")), float(d))
        edges2 = [(i, j, d) for (i, j), d in edge_map.items()]

        sample = build_cluster_sample(
            cluster_id=sample_id,          # reuse as unique sample id
            idx_all=idx_all2,
            idx_large=idx_large2,
            idx_small=idx_small2,
            pos=centroids,
            scale=scales,
            quat=quat,
            extent=extent,
            is_large_global=is_large,
            center_mode=cfg.center_mode,
            edges_global=edges2,
        )
        sample["large_scale_threshold"] = float(cfg.large_scale_threshold)

        # provenance tags
        sample["run_idx"] = 0
        sample["k_clusters"] = -1
        sample["kmeans_seed"] = int(cfg.kmeans_seed)
        sample["anchor_type"] = str(anchor_type)  # "coarse" or "void"
        sample["anchor_id"] = int(anchor_id)
        sample["cluster_uid"] = f"radius_{anchor_type}_sid{sample_id}_aid{anchor_id}"

        kept += 1
        return sample

    # Main sample-generation loop
    max_attempts = 50 * target
    while kept < target and attempts < max_attempts:
        attempts += 1
        sample_id = kept  # stable id for saved cluster_id

        use_coarse = (rng_samples.random() < float(cfg.frac_coarse_anchored))

        if use_coarse:
            # ----------------------------
            # Coarse-anchored sampling
            # ----------------------------
            li = int(rng_samples.integers(0, len(idx_large_global)))
            anchor_g = int(idx_large_global[li])
            r_coarse = float(scales[anchor_g])
            R = compute_crop_radius(cfg, r_coarse)

            idx_all = radius_crop_indices(tree_all, centroids[anchor_g], R)
            s = build_one_sample(sample_id, idx_all, anchor_type="coarse", anchor_id=anchor_g)
            if s is not None:
                samples.append(s)

        else:
            # ----------------------------
            # Void-anchored sampling (near a random coarse particle)
            # ----------------------------
            li = int(rng_samples.integers(0, len(idx_large_global)))
            anchor_g = int(idx_large_global[li])
            r_coarse = float(scales[anchor_g])
            R = compute_crop_radius(cfg, r_coarse)

            ok = False
            for _ in range(int(cfg.void_max_tries)):
                # sample an offset direction and magnitude
                v = rng_samples.normal(size=(3,))
                nv = float(np.linalg.norm(v))
                if nv < 1e-8:
                    continue
                v = v / nv
                mag = float(rng_samples.uniform(0.0, cfg.void_offset_beta * r_coarse))
                p = centroids[anchor_g] + (mag * v).astype(np.float32)

                # reject if inside any coarse "sphere" (cheap proxy)
                # query nearby large centers within some bound
                # Use tree over large particles; get candidate large indices
                
                cand_local = tree_large.query_radius(
                    p[None, :],
                    r=float(cfg.coarse_reject_alpha * r_large_max)
                )[0]
                if len(cand_local) > 0:
                    cand_global = idx_large_global[cand_local]
                    d = np.linalg.norm(centroids[cand_global] - p[None, :], axis=1)
                    # inside coarse envelope if d < alpha * r_large
                    if np.any(d < (cfg.coarse_reject_alpha * scales[cand_global])):
                        continue

                # accept void anchor
                ok = True
                idx_all = radius_crop_indices(tree_all, p, R)
                s = build_one_sample(sample_id, idx_all, anchor_type="void", anchor_id=anchor_g)
                if s is not None:
                    samples.append(s)
                break

            # if not ok or s None, just continue loop; attempts increments
    if kept < target:
        print(f"Warning: only generated {kept}/{target} samples after {attempts} attempts. "
              f"Consider increasing crop radius or relaxing min_*.")
              
    run_specs = [("radius_sampling", int(cfg.n_samples), float(cfg.frac_coarse_anchored))]
    print(f"Kept {len(samples)} base radius-cropped samples after filtering; attempts={attempts}")


    if len(samples) == 0:
        raise ValueError("No samples passed filters. Reduce min_all/min_large/min_small or increase crop radius / n_samples.")
        
    # Split BEFORE augmentation (prevents leakage of same cluster across train/test)
    order = np.arange(len(samples))
    rng_split = np.random.default_rng(cfg.split_seed)
    rng_split.shuffle(order)
    split = int(cfg.train_frac * len(samples))
    base_train = [samples[i] for i in order[:split]]
    base_test = [samples[i] for i in order[split:]]

    # Augment within each partition
    rng_aug_train = np.random.default_rng(cfg.aug_seed)
    rng_aug_test = np.random.default_rng(cfg.aug_seed + 1)  # different stream, still deterministic

    train_combined = augment_partition(base_train, cfg, rng_aug_train)
    test_combined = augment_partition(base_test, cfg, rng_aug_test)

    # Project into four datasets
    train_all = [project_sample(s, "all") for s in train_combined]
    test_all = [project_sample(s, "all") for s in test_combined]

    train_large = [project_sample(s, "large") for s in train_combined]
    test_large = [project_sample(s, "large") for s in test_combined]

    train_small = [project_sample(s, "small") for s in train_combined]
    test_small = [project_sample(s, "small") for s in test_combined]

    meta = {
        "k_clusters_list": [],
        "kmeans_seed_base": int(cfg.kmeans_seed),
        "kmeans_run_specs": run_specs,  # list of (run_idx, k, seed, kept_clusters)
        "num_kmeans_runs": 0,
        "large_scale_threshold": cfg.large_scale_threshold,
        "center_mode": cfg.center_mode,
        "min_all": cfg.min_all,
        "min_large": cfg.min_large,
        "min_small": cfg.min_small,
        "max_all": cfg.max_all,
        "max_large": cfg.max_large,
        "max_small": cfg.max_small,
        "large_edge_factor": cfg.large_edge_factor,
        "small_edge_factor": cfg.small_edge_factor,
        "train_frac": cfg.train_frac,
        "split_seed": cfg.split_seed,
        "n_augs_per_cluster": cfg.n_augs_per_cluster,
        "aug_rotate": cfg.aug_rotate,
        "aug_translate_sigma": cfg.aug_translate_sigma,
        "aug_seed": cfg.aug_seed,
        "num_base_samples": len(samples),
        "num_train_base": len(base_train),
        "num_test_base": len(base_test),
        "num_train_total": len(train_combined),
        "num_test_total": len(test_combined),
        "sampling_mode": "radius_sampling" if cfg.use_radius_sampling else "kmeans",
        "n_samples": int(cfg.n_samples),
        "frac_coarse_anchored": float(cfg.frac_coarse_anchored),
        "crop_radius_mode": str(cfg.crop_radius_mode),
        "crop_radius_beta": float(cfg.crop_radius_beta),
        "crop_radius_abs": float(cfg.crop_radius_abs),
        "void_offset_beta": float(cfg.void_offset_beta),
        "coarse_reject_alpha": float(cfg.coarse_reject_alpha),
    }

    out_dir = os.path.dirname(cfg.out_path_combined) or "."
    os.makedirs(out_dir, exist_ok=True)

    # Save COMBINED
    np.savez(
        cfg.out_path_combined,
        train=np.array(train_combined, dtype=object),
        test=np.array(test_combined, dtype=object),
        meta=np.array([meta], dtype=object),
    )
    print(f"Saved COMBINED: {cfg.out_path_combined}")

    # Save ALL-only
    np.savez(
        cfg.out_path_all,
        train=np.array(train_all, dtype=object),
        test=np.array(test_all, dtype=object),
        meta=np.array([meta], dtype=object),
    )
    print(f"Saved ALL: {cfg.out_path_all}")

    # Save LARGE-only
    np.savez(
        cfg.out_path_large,
        train=np.array(train_large, dtype=object),
        test=np.array(test_large, dtype=object),
        meta=np.array([meta], dtype=object),
    )
    print(f"Saved LARGE: {cfg.out_path_large}")

    # Save SMALL-only
    np.savez(
        cfg.out_path_small,
        train=np.array(train_small, dtype=object),
        test=np.array(test_small, dtype=object),
        meta=np.array([meta], dtype=object),
    )
    print(f"Saved SMALL: {cfg.out_path_small}")

    print(f"Base clusters: {len(samples)}")
    print(f"Train total: {len(train_combined)} | Test total: {len(test_combined)}")
    #After saving COMBINED
    mn, mx = particle_count_stats(train_combined, "cluster_all")
    print(f"COMBINED (train) particles per cluster: min={mn}, max={mx}")

    mn, mx = particle_count_stats(test_combined, "cluster_all")
    print(f"COMBINED (test)  particles per cluster: min={mn}, max={mx}")

    #After saving ALL
    mn, mx = particle_count_stats(train_all, "cluster_all")
    print(f"ALL (train) particles per cluster: min={mn}, max={mx}")

    mn, mx = particle_count_stats(test_all, "cluster_all")
    print(f"ALL (test)  particles per cluster: min={mn}, max={mx}")

    #After saving LARGE
    mn, mx = particle_count_stats(train_large, "cluster_large")
    print(f"LARGE (train) particles per cluster: min={mn}, max={mx}")

    mn, mx = particle_count_stats(test_large, "cluster_large")
    print(f"LARGE (test)  particles per cluster: min={mn}, max={mx}")

    #After saving SMALL
    mn, mx = particle_count_stats(train_small, "cluster_small")
    print(f"SMALL (train) particles per cluster: min={mn}, max={mx}")

    mn, mx = particle_count_stats(test_small, "cluster_small")
    print(f"SMALL (test)  particles per cluster: min={mn}, max={mx}")

if __name__ == "__main__":
    cfg = Config(
        use_radius_sampling=True,
        n_samples=1000,
        frac_coarse_anchored=0.8,
        crop_radius_mode="coarse_scaled",
        crop_radius_beta=8.0,
        void_offset_beta=3.0,
        coarse_reject_alpha=1.0,
        void_max_tries=20,

        kmeans_seed=12345,
        split_seed=2026,
        large_scale_threshold=50.0,
        center_mode="all",
        min_all=5,
        min_large=3,
        min_small=1,

        # Graph
        large_edge_factor=1.5,
        small_edge_factor=2.0,

        # Augmentation
        n_augs_per_cluster=8,
        aug_rotate=True,
        aug_translate_sigma=0.0,
        aug_seed=777,
    )
    main(cfg)




if not cfg.use_radius_sampling:
    raise NotImplementedError("KMeans path disabled in this version; set use_radius_sampling=True.")

