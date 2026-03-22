import os
import shutil
from dataclasses import dataclass
from typing import List, Tuple, Optional
 
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
from scipy.optimize import linear_sum_assignment
 
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm
 
# torch.autograd.set_detect_anomaly(True)
 
GAUGE_W = 0.5
SIZE_ANCHOR_EPOCHS = 5
 
 
def clear_folder(path: str) -> None:
    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path, exist_ok=True)
 
 
def pc11_log_to_physical_torch(pc11_log: torch.Tensor) -> torch.Tensor:
    out = pc11_log.clone()
    out[..., 3:7] = torch.exp(out[..., 3:7])
    return out
 
 
def center_point_cloud(pc: np.ndarray, large_scale_threshold: float = None):
    assert pc.shape[1] == 11
    coords = pc[:, 0:3]
    rest = pc[:, 3:11]   # size/extent transformed to log-space; quaternion unchanged
    rest = rest.copy()
    rest[:, 0:4] = np.log(np.clip(rest[:, 0:4], a_min=1e-6, a_max=None))
 
    center = coords.mean(axis=0, keepdims=True)
    coords = coords - center
    rms_scale = float(np.sqrt((coords ** 2).sum(axis=1).mean()))
    rms_scale = max(rms_scale, 1e-6)
    coords = coords / rms_scale
    pc_out = np.concatenate([coords, rest], axis=1)
 
    N = pc.shape[0]
    mask_coarse = np.ones(N, dtype=bool)
    mask_fine = np.ones(N, dtype=bool)
    scale = rms_scale
    return pc_out.astype(np.float32), center.squeeze(0), scale, mask_coarse, mask_fine
 
 
def denormalize_xyz(xyz: np.ndarray, center: np.ndarray, scale: float):
    return xyz * scale + center
 
 
def pc11_denormalize(pc11: np.ndarray, center: np.ndarray, scale: float) -> np.ndarray:
    pc = pc11.copy()
    pc[:, 3:7] = np.exp(pc[:, 3:7])
    pc[:, :3] = pc[:, :3] * scale + center[None, :]
    return pc
 
 
def random_point_dropout(*args, **kwargs):
    raise RuntimeError("random_point_dropout is disabled: training uses full fixed-size point clouds only.")
 
 
def masked_max(x: torch.Tensor, mask: torch.Tensor, dim: int):
    m = mask.unsqueeze(1)
    x = x.masked_fill(~m, -1e9)
    return torch.max(x, dim=dim)[0]
 
 
def quat_canonicalize_xyzw_torch(q: torch.Tensor) -> torch.Tensor:
    w = q[..., 3:4]
    sign = torch.where(w < 0, -torch.ones_like(w), torch.ones_like(w))
    return q * sign
 
 
def quat_normalize_xyzw_torch(q: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return q / torch.linalg.norm(q, dim=-1, keepdim=True).clamp_min(eps)
 
 
def quat_geodesic_loss_xyzw(q_pred: torch.Tensor, q_true: torch.Tensor) -> torch.Tensor:
    q_pred = quat_normalize_xyzw_torch(q_pred)
    q_true = quat_normalize_xyzw_torch(q_true)
    q_pred = quat_canonicalize_xyzw_torch(q_pred)
    q_true = quat_canonicalize_xyzw_torch(q_true)
    dot = torch.sum(q_pred * q_true, dim=-1).clamp(-1.0, 1.0)
    return 1.0 - torch.abs(dot)
 
 
def quat_xyzw_to_rotmat_torch(q: torch.Tensor) -> torch.Tensor:
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    x, y, z, w = q.unbind(dim=-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    R = torch.stack([
        1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy),
        2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx),
        2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy),
    ], dim=-1).reshape(q.shape[:-1] + (3, 3))
    return R
 
 
def so3_geodesic_angle(Ra: torch.Tensor, Rb: torch.Tensor) -> torch.Tensor:
    R = Ra.transpose(-1, -2) @ Rb
    tr = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos = ((tr - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return torch.acos(cos)
 
 
def quat_xyzw_to_rot6d_torch(q: torch.Tensor) -> torch.Tensor:
    q = quat_normalize_xyzw_torch(q)
    q = quat_canonicalize_xyzw_torch(q)
    x, y, z, w = q.unbind(dim=-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r00 = 1 - 2 * (yy + zz)
    r01 = 2 * (xy - wz)
    r10 = 2 * (xy + wz)
    r11 = 1 - 2 * (xx + zz)
    r20 = 2 * (xz - wy)
    r21 = 2 * (yz + wx)
    return torch.stack([r00, r10, r20, r01, r11, r21], dim=-1)
 
 
def anisotropy_gate_from_se(tse_m: torch.Tensor, k: float = 0.25) -> torch.Tensor:
    logs = tse_m[:, 1:4]
    d = (logs.max(dim=-1).values - logs.min(dim=-1).values).abs()
    w = (d / k).clamp(0.0, 1.0)
    return 0.10 + 0.90 * w
 
 
def non_overlap_matched(pred_slots: torch.Tensor):
    if pred_slots.shape[0] <= 1:
        return pred_slots.new_zeros(())
    pos = pred_slots[:, 0:3]
    scale = pred_slots[:, 3:4]
    extent = pred_slots[:, 4:7]
    radii = (scale * extent.mean(dim=-1, keepdim=True)).squeeze(-1)
    D = torch.cdist(pos, pos)
    diag_mask = torch.eye(D.size(0), device=D.device, dtype=torch.bool)
    D = D.masked_fill(diag_mask, 1e9)
    r_i = radii.unsqueeze(1)
    r_j = radii.unsqueeze(0)
    overlap = torch.relu(r_i + r_j - D)
    overlap = overlap.masked_fill(diag_mask, 0.0)
    return (overlap ** 2).mean()
 
 
def ramp(epoch, start, end, minv=0.0, maxv=1.0):
    if epoch <= start:
        return minv
    if epoch >= end:
        return maxv
    t = (epoch - start) / float(end - start)
    return minv + t * (maxv - minv)
 
 
class ReadDatasetVarLen(Dataset):
    def __init__(self, source):
        self.data = source
 
    def __len__(self):
        return len(self.data)
 
    def __getitem__(self, index):
        item = self.data[index]
        if isinstance(item, tuple):
            if len(item) == 6:
                pc, adj_matrix, edge_distance, edge_misorientation, mask_coarse, mask_fine = item
            else:
                raise ValueError("Invalid dataset tuple length")
        else:
            raise ValueError("Dataset item must be graph tuple")
 
        pc = np.asarray(pc, dtype=np.float32)
        x = torch.from_numpy(pc)
        adj_matrix = torch.from_numpy(np.asarray(adj_matrix, dtype=np.float32))
        edge_distance = torch.from_numpy(np.asarray(edge_distance, dtype=np.float32))
        edge_misorientation = torch.from_numpy(np.asarray(edge_misorientation, dtype=np.float32))
        mask_coarse = torch.from_numpy(np.asarray(mask_coarse, dtype=np.bool_))
        mask_fine = torch.from_numpy(np.asarray(mask_fine, dtype=np.bool_))
        return x, adj_matrix, edge_distance, edge_misorientation, mask_coarse, mask_fine
 
 
def make_collate_varlen(nmax: int):
    def collate_varlen(batch):
        if isinstance(batch[0], (tuple, list)) and len(batch[0]) == 6:
            xs = [b[0] for b in batch]
            adjs = [b[1] for b in batch]
            edge_dists = [b[2] for b in batch]
            edge_misoris = [b[3] for b in batch]
            coarse_list = [b[4] for b in batch]
            fine_list = [b[5] for b in batch]
        else:
            raise ValueError("Expected 6-tuple batch entries")
 
        C = xs[0].shape[1]
        Nmax = int(nmax)
        x_pad = xs[0].new_zeros((len(xs), Nmax, C))
        mask_valid = torch.zeros((len(xs), Nmax), dtype=torch.bool)
        adj_pad = torch.zeros((len(xs), Nmax, Nmax), dtype=torch.float32)
        edge_dist_pad = torch.zeros((len(xs), Nmax, Nmax), dtype=torch.float32)
        edge_misori_pad = torch.zeros((len(xs), Nmax, Nmax), dtype=torch.float32)
        mask_coarse = torch.zeros((len(xs), Nmax), dtype=torch.bool)
        mask_fine = torch.zeros((len(xs), Nmax), dtype=torch.bool)
 
        for i, x in enumerate(xs):
            n = min(x.shape[0], Nmax)
            x_pad[i, :n] = x[:n]
            mask_valid[i, :n] = True
            adj_pad[i, :n, :n] = adjs[i][:n, :n]
            edge_dist_pad[i, :n, :n] = edge_dists[i][:n, :n]
            edge_misori_pad[i, :n, :n] = edge_misoris[i][:n, :n]
            mask_coarse[i, :n] = coarse_list[i][:n].to(dtype=torch.bool)
            mask_fine[i, :n] = fine_list[i][:n].to(dtype=torch.bool)
 
        pair_mask = mask_valid.unsqueeze(2) & mask_valid.unsqueeze(1)
        adj_pad = adj_pad * pair_mask.to(adj_pad.dtype)
        edge_dist_pad = edge_dist_pad * pair_mask.to(edge_dist_pad.dtype)
        edge_misori_pad = edge_misori_pad * pair_mask.to(edge_misori_pad.dtype)
        mask_coarse = mask_coarse & mask_valid
        mask_fine = mask_fine & mask_valid
 
        return x_pad, mask_valid, adj_pad, edge_dist_pad, edge_misori_pad, mask_coarse, mask_fine
 
    return collate_varlen
 
 
def get_dataloaders(np_array: np.ndarray, batch_size: int, collate_fn, train_split: float = 0.9, shuffle: bool = True,
                    num_workers: int = 0, pin_memory: bool = True) -> Tuple[DataLoader, DataLoader, Dataset, Dataset]:
    ds = ReadDatasetVarLen(np_array)
    n_train = int(len(ds) * train_split)
    n_test = len(ds) - n_train
    train_set, test_set = torch.utils.data.random_split(ds, [n_train, n_test])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                              pin_memory=pin_memory, collate_fn=collate_fn)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                             pin_memory=pin_memory, collate_fn=collate_fn)
    return train_loader, test_loader, train_set, test_set
 
 
# visualization helpers preserved
 
def _quat_to_rotmat_xyzw(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    if n <= 0:
        return np.eye(3, dtype=np.float64)
    q = q / n
    x, y, z, w = q
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array([
        [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
        [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
        [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
    ], dtype=np.float64)
 
 
def _plot_glyph_axes_11d(ax, X11: np.ndarray, max_glyphs: int = 250, lw: float = 0.6, alpha: float = 0.35,
                         show_centroids: bool = True, centroid_s: float = 4.0, use_scale_times_extent: bool = True):
    if X11 is None or len(X11) == 0:
        return
    X11 = np.asarray(X11)
    N = X11.shape[0]
    if N > max_glyphs:
        idx = np.random.choice(N, max_glyphs, replace=False)
        X11 = X11[idx]
    pos = X11[:, 0:3]
    scale = X11[:, 3]
    extent = X11[:, 4:7]
    quat = X11[:, 7:11]
    axes_len = extent * scale[:, None] if use_scale_times_extent else extent
    axes_len = np.maximum(axes_len, 1e-6)
    if show_centroids:
        ax.scatter(pos[:, 0], pos[:, 2], pos[:, 1], marker=".", alpha=0.6, s=centroid_s)
 
    def _line(p0, p1):
        ax.plot([p0[0], p1[0]], [p0[2], p1[2]], [p0[1], p1[1]], linewidth=lw, alpha=alpha)
 
    for i in range(X11.shape[0]):
        p = pos[i]
        R = _quat_to_rotmat_xyzw(quat[i])
        a, b, c = axes_len[i]
        vx = R[:, 0] * a
        vy = R[:, 1] * b
        vz = R[:, 2] * c
        _line(p - vx, p + vx)
        _line(p - vy, p + vy)
        _line(p - vz, p + vz)
 
 
def _auto_limits_from_centroids(ax, X11: np.ndarray, pad: float = 0.05):
    if X11 is None or len(X11) == 0:
        return
    X11 = np.asarray(X11)
    P = X11[:, :3]
    mn = P.min(axis=0)
    mx = P.max(axis=0)
    span = np.maximum(mx - mn, 1e-6)
    mn = mn - pad * span
    mx = mx + pad * span
    ax.set_xlim3d(mn[0], mx[0])
    ax.set_ylim3d(mn[2], mx[2])
    ax.set_zlim3d(mn[1], mx[1])
 
 
def plot_pc_batch(
    pc_in: np.ndarray,
    pc_out: np.ndarray,
    conf_out: np.ndarray,
    encoded_features: np.ndarray,
    meta,
    mask_valid,
    show: bool = True,
    save: bool = False,
    name: Optional[str] = None,
    fig_count: int = 9,
    sizex: int = 12,
    sizey: int = 6,
    spacing: float = 0.05,
    show_centroids: bool = True,
    top_nt: Optional[int] = None,
    conf_tau: Optional[float] = 0.2,
):
    """
    World-space visualization using oriented ellipsoid wireframes/surfaces.
    Matches the original AE viewing style while supporting vector latents.
    """
 
    TOP_COLOR = "#2A7F9E"
    BOT_COLOR = "#D97728"
 
    WIRE_LW_TOP = 0.7
    WIRE_A_TOP = 0.5
 
    WIRE_LW_BOT = 0.6
    WIRE_A_BOT = 0.8
    SURF_A = 0.10
 
    def quat_to_rotmat_xyzw(q):
        q = np.asarray(q, dtype=np.float64)
        n = np.linalg.norm(q)
        if n <= 0:
            return np.eye(3, dtype=np.float64)
        q = q / n
        x, y, z, w = q
        xx, yy, zz = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        wx, wy, wz = w * x, w * y, w * z
        return np.array([
            [1 - 2 * (yy + zz), 2 * (xy - wz),     2 * (xz + wy)],
            [2 * (xy + wz),     1 - 2 * (xx + zz), 2 * (yz - wx)],
            [2 * (xz - wy),     2 * (yz + wx),     1 - 2 * (xx + yy)],
        ], dtype=np.float64)
 
    def make_unit_ellipsoid(nu=14, nv=10):
        u = np.linspace(0, 2 * np.pi, nu)
        v = np.linspace(0, np.pi, nv)
        uu, vv = np.meshgrid(u, v)
        x = np.cos(uu) * np.sin(vv)
        y = np.sin(uu) * np.sin(vv)
        z = np.cos(vv)
        return x, y, z
 
    def apply_ellipsoid_transform(X, Y, Z, center, radii, R):
        a, b, c = radii
        P = np.stack([a * X, b * Y, c * Z], axis=-1)
        Pw = P @ R.T
        Pw += center.reshape(1, 1, 3)
        return Pw[..., 0], Pw[..., 1], Pw[..., 2]
 
    def sample_recon_indices(cfull, nmax_this, target_n=None, tau=0.2):
        if target_n is not None:
            k = int(min(target_n, nmax_this))
            order = np.argsort(-cfull)
            return order[:k]
        idx = np.where(cfull >= tau)[0]
        if idx.size == 0:
            idx = np.array([int(np.argmax(cfull))], dtype=np.int64)
        return idx
 
    pc1 = pc_in[:fig_count]
    pc2 = pc_out[:fig_count]
    feats = encoded_features[:fig_count]
 
    fig = plt.figure(figsize=(sizex, sizey))
    Xu, Yu, Zu = make_unit_ellipsoid()
 
    for i in range(fig_count * 3):
        row = i // fig_count
        col = i % fig_count
        center, scale = meta[col]
 
        if row == 0:
            ax = fig.add_subplot(3, fig_count, i + 1, projection="3d")
            X = pc11_denormalize(np.asarray(pc1[col]), center, scale)
            valid = mask_valid[col].cpu().numpy()
            X = X[valid]
 
            pos = X[:, 0:3]
            radii = X[:, 3:4] * X[:, 4:7]
            quat = X[:, 7:11]
 
            if show_centroids and pos.shape[0] > 0:
                ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], s=6, alpha=0.55)
 
            for p, r, q in zip(pos, radii, quat):
                R = quat_to_rotmat_xyzw(q)
                Xw, Yw, Zw = apply_ellipsoid_transform(Xu, Yu, Zu, p, r, R)
                ax.plot_surface(
                    Xw, Yw, Zw,
                    rstride=1, cstride=1,
                    linewidth=0,
                    alpha=SURF_A,
                    color=TOP_COLOR,
                    shade=True,
                )
                ax.plot_wireframe(
                    Xw, Yw, Zw,
                    linewidth=WIRE_LW_TOP,
                    alpha=WIRE_A_TOP,
                    color=TOP_COLOR,
                )
 
            if pos.shape[0] > 0:
                _auto_limits_from_centroids(ax, pos)
            ax.set_title(f"Input N={X.shape[0]}", fontsize=9, pad=4)
            ax.set_axis_off()
 
        elif row == 1:
            ax = fig.add_subplot(3, fig_count, i + 1)
            f = np.asarray(feats[col])
 
            if f.ndim == 1:
                ax.plot(f)
                ax.set_title(f"latent {f.shape[0]}", fontsize=8)
            elif f.ndim == 2:
                ax.imshow(f, cmap="coolwarm", aspect="auto")
                ax.set_title(f"latent {f.shape[0]}×{f.shape[1]}", fontsize=8)
            elif f.ndim == 3:
                f2d = f.mean(axis=0)
                ax.imshow(f2d, cmap="coolwarm")
                ax.set_title(f"latent {f2d.shape[0]}×{f2d.shape[1]}", fontsize=8)
            else:
                flat = f.reshape(-1)
                ax.plot(flat)
                ax.set_title(f"latent {flat.shape[0]}", fontsize=8)
 
            ax.set_axis_off()
 
        else:
            ax = fig.add_subplot(3, fig_count, i + 1, projection="3d")
            Xfull = pc11_denormalize(np.asarray(pc2[col]), center, scale)
            cfull = np.asarray(conf_out[col]).reshape(-1)
 
            if top_nt is not None:
                valid_input_n = int(mask_valid[col].sum().item())
                idx = sample_recon_indices(cfull, Xfull.shape[0], target_n=valid_input_n, tau=conf_tau or 0.2)
            else:
                idx = sample_recon_indices(cfull, Xfull.shape[0], target_n=None, tau=conf_tau or 0.2)
 
            X = Xfull[idx]
            csel = cfull[idx]
 
            pos = X[:, 0:3]
            radii = X[:, 3:4] * X[:, 4:7]
            quat = X[:, 7:11]
 
            if show_centroids and pos.shape[0] > 0:
                ax.scatter(pos[:, 0], pos[:, 1], pos[:, 2], s=6, alpha=0.6, color=BOT_COLOR)
 
            for p, r, q, cc in zip(pos, radii, quat, csel):
                R = quat_to_rotmat_xyzw(q)
                Xw, Yw, Zw = apply_ellipsoid_transform(Xu, Yu, Zu, p, r, R)
                ax.plot_surface(
                    Xw, Yw, Zw,
                    rstride=1, cstride=1,
                    linewidth=0,
                    alpha=SURF_A,
                    color=BOT_COLOR,
                    shade=True,
                )
                ax.plot_wireframe(
                    Xw, Yw, Zw,
                    linewidth=WIRE_LW_BOT,
                    alpha=WIRE_A_BOT * float(np.clip(cc, 0.05, 1.0)),
                    color=BOT_COLOR,
                )
 
            if pos.shape[0] > 0:
                _auto_limits_from_centroids(ax, pos)
            ax.set_title(f"Recon N={X.shape[0]}", fontsize=9, pad=4)
            ax.set_axis_off()
 
    plt.subplots_adjust(wspace=spacing, hspace=spacing)
 
    if save and name is not None:
        fig.savefig(name + ".png", dpi=200)
        plt.close(fig)
 
    if show:
        plt.show()
    else:
        return fig
 
 
 
def build_edges_from_dense(xyz_pad: torch.Tensor, adj: torch.Tensor, edge_dist: torch.Tensor, edge_misori: torch.Tensor,
                           mask: torch.Tensor):
    B, Nmax, _ = xyz_pad.shape
    device = xyz_pad.device
    with torch.no_grad():
        counts = []
        for b in range(B):
            pair_valid = mask[b].unsqueeze(1) & mask[b].unsqueeze(0)
            ecount = int(((adj[b] > 0) & pair_valid).sum().item())
            counts.append(ecount)
        Emax = max(1, max(counts) if len(counts) > 0 else 1)
 
    edge_index = torch.zeros((B, 2, Emax), dtype=torch.long, device=device)
    edge_attr = torch.zeros((B, Emax, 5), dtype=xyz_pad.dtype, device=device)
    edge_mask = torch.zeros((B, Emax), dtype=torch.bool, device=device)
 
    with torch.no_grad():
        for b in range(B):
            pair_valid = mask[b].unsqueeze(1) & mask[b].unsqueeze(0)
            emat = (adj[b] > 0) & pair_valid
            edges = torch.nonzero(emat, as_tuple=False)
            ecount = min(Emax, edges.shape[0])
            if ecount == 0:
                continue
            src = edges[:ecount, 0]
            dst = edges[:ecount, 1]
            delta = xyz_pad[b, dst] - xyz_pad[b, src]
            edge_index[b, 0, :ecount] = src
            edge_index[b, 1, :ecount] = dst
            edge_attr[b, :ecount, 0:3] = delta
            edge_attr[b, :ecount, 3] = edge_dist[b, src, dst]
            edge_attr[b, :ecount, 4] = edge_misori[b, src, dst]
            edge_mask[b, :ecount] = True
    return edge_index, edge_attr, edge_mask
 
 
class GATv2Layer(nn.Module):
    def __init__(self, d_hidden: int, d_edge: int = 5):
        super().__init__()
        self.q = nn.Linear(d_hidden, d_hidden)
        self.k = nn.Linear(d_hidden, d_hidden)
        self.v = nn.Linear(d_hidden, d_hidden)
        self.e = nn.Linear(d_edge, d_hidden)
        self.a = nn.Linear(d_hidden, 1)
        self.out = nn.Linear(d_hidden, d_hidden)
        self.norm1 = nn.LayerNorm(d_hidden)
        self.ffn = nn.Sequential(nn.Linear(d_hidden, 2 * d_hidden), nn.ReLU(), nn.Linear(2 * d_hidden, d_hidden))
        self.norm2 = nn.LayerNorm(d_hidden)
 
    def forward(self, h: torch.Tensor, mask: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor,
                edge_mask: torch.Tensor):
        B, N, C = h.shape
        out = torch.zeros_like(h)
        for b in range(B):
            hb = h[b]
            qn = self.q(hb)
            kn = self.k(hb)
            vn = self.v(hb)
            eb = self.e(edge_attr[b])
            eidx = edge_index[b]
            em = edge_mask[b]
            if em.any():
                src = eidx[0, em]
                dst = eidx[1, em]
                valid_edge = mask[b, src] & mask[b, dst]
                src = src[valid_edge]
                dst = dst[valid_edge]
                if src.numel() > 0:
                    logits = self.a(torch.tanh(qn[dst] + kn[src] + eb[em][valid_edge])).squeeze(-1)
 
                    per_dst_max = torch.full((N,), -1e9, device=hb.device, dtype=hb.dtype)
                    per_dst_max.scatter_reduce_(0, dst, logits, reduce="amax", include_self=True)
                    stable_logits = logits - per_dst_max[dst]
                    exp_logits = torch.exp(stable_logits)
                    per_dst_sum = torch.zeros((N,), device=hb.device, dtype=hb.dtype)
                    per_dst_sum.index_add_(0, dst, exp_logits)
                    attn = exp_logits / per_dst_sum[dst].clamp_min(1e-12)
 
                    msg = vn[src] + eb[em][valid_edge]
                    agg = torch.zeros((N, C), device=hb.device, dtype=hb.dtype)
                    agg.index_add_(0, dst, attn.unsqueeze(-1) * msg)
                    out[b] = self.out(agg)
        h = self.norm1(h + out)
        h = self.norm2(h + self.ffn(h))
        h = h * mask.unsqueeze(-1).to(h.dtype)
        if torch.isnan(h).any():
            raise RuntimeError("NaN detected")
        return h
 
 
def rot6d_to_rotmat(rot6d: torch.Tensor) -> torch.Tensor:
    a1 = rot6d[..., 0:3]
    a2 = rot6d[..., 3:6]
    b1 = F.normalize(a1, dim=-1)
    proj = (b1 * a2).sum(dim=-1, keepdim=True)
    b2 = F.normalize(a2 - proj * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)
 
 
def rotmat_to_quat_xyzw(R: torch.Tensor) -> torch.Tensor:
    assert R.shape[-2:] == (3, 3)
    m00 = R[..., 0, 0]
    m11 = R[..., 1, 1]
    m22 = R[..., 2, 2]
 
    trace = m00 + m11 + m22
 
    qw = torch.zeros_like(trace)
    qx = torch.zeros_like(trace)
    qy = torch.zeros_like(trace)
    qz = torch.zeros_like(trace)
 
    cond = trace > 0
 
    t = (torch.sqrt(torch.clamp(trace[cond] + 1.0, min=1e-8)) * 2.0).clamp_min(1e-8)
    qw[cond] = 0.25 * t
    qx[cond] = (R[..., 2, 1][cond] - R[..., 1, 2][cond]) / t
    qy[cond] = (R[..., 0, 2][cond] - R[..., 2, 0][cond]) / t
    qz[cond] = (R[..., 1, 0][cond] - R[..., 0, 1][cond]) / t
 
    cond2 = (~cond) & (m00 > m11) & (m00 > m22)
    t = (torch.sqrt(torch.clamp(1.0 + m00[cond2] - m11[cond2] - m22[cond2], min=1e-8)) * 2.0).clamp_min(1e-8)
    qw[cond2] = (R[..., 2, 1][cond2] - R[..., 1, 2][cond2]) / t
    qx[cond2] = 0.25 * t
    qy[cond2] = (R[..., 0, 1][cond2] + R[..., 1, 0][cond2]) / t
    qz[cond2] = (R[..., 0, 2][cond2] + R[..., 2, 0][cond2]) / t
 
    cond3 = (~cond) & (~cond2) & (m11 > m22)
    t = (torch.sqrt(torch.clamp(1.0 + m11[cond3] - m00[cond3] - m22[cond3], min=1e-8)) * 2.0).clamp_min(1e-8)
    qw[cond3] = (R[..., 0, 2][cond3] - R[..., 2, 0][cond3]) / t
    qx[cond3] = (R[..., 0, 1][cond3] + R[..., 1, 0][cond3]) / t
    qy[cond3] = 0.25 * t
    qz[cond3] = (R[..., 1, 2][cond3] + R[..., 2, 1][cond3]) / t
 
    cond4 = (~cond) & (~cond2) & (~cond3)
    t = (torch.sqrt(torch.clamp(1.0 + m22[cond4] - m00[cond4] - m11[cond4], min=1e-8)) * 2.0).clamp_min(1e-8)
    qw[cond4] = (R[..., 1, 0][cond4] - R[..., 0, 1][cond4]) / t
    qx[cond4] = (R[..., 0, 2][cond4] + R[..., 2, 0][cond4]) / t
    qy[cond4] = (R[..., 1, 2][cond4] + R[..., 2, 1][cond4]) / t
    qz[cond4] = 0.25 * t
 
    q = torch.stack([qx, qy, qz, qw], dim=-1)
    q = quat_normalize_xyzw_torch(q)
    if torch.isnan(q).any():
        raise RuntimeError("NaN detected")
    return q
 
 
class ParticleGraphEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Linear(14, cfg.d_hidden)
        self.gat = nn.ModuleList([GATv2Layer(cfg.d_hidden, 5) for _ in range(cfg.n_gat_layers)])
        enc_layer = nn.TransformerEncoderLayer(d_model=cfg.d_hidden, nhead=4, dim_feedforward=4 * cfg.d_hidden,
                                               batch_first=True)
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.count_mlp = nn.Sequential(nn.Linear(1, cfg.d_hidden), nn.ReLU(), nn.Linear(cfg.d_hidden, cfg.d_hidden))
        self.out = nn.Sequential(nn.Linear(cfg.d_hidden * 3, cfg.d_hidden), nn.ReLU(), nn.Linear(cfg.d_hidden, cfg.latent_dim))
        self.coarse_latent_head = nn.Sequential(
            nn.Linear(cfg.d_hidden, cfg.d_hidden),
            nn.ReLU(),
            nn.Linear(cfg.d_hidden, cfg.latent_dim // 2)
        )
        self.coarse_projector = nn.Sequential(
            nn.Linear(cfg.latent_dim, cfg.d_hidden),
            nn.ReLU(),
            nn.Linear(cfg.d_hidden, cfg.latent_dim // 2)
        )
 
    def forward(self, x_pad: torch.Tensor, mask: torch.Tensor, adj: torch.Tensor, edge_dist: torch.Tensor,
                edge_misori: torch.Tensor, mask_coarse: torch.Tensor):
        B, N, C = x_pad.shape
        assert C == 11
        xyz = x_pad[..., 0:3]
        logse = x_pad[..., 3:7]
        q = x_pad[..., 7:11]
        rot6d = quat_xyzw_to_rot6d_torch(q)
        ones = torch.ones((B, N, 1), device=x_pad.device, dtype=x_pad.dtype)
        node = torch.cat([xyz, logse, rot6d, ones], dim=-1)
        assert node.shape[-1] == 14
        h = self.embed(node)
        h = h * mask.unsqueeze(-1).to(h.dtype)
        edge_index, edge_attr, edge_mask = build_edges_from_dense(xyz, adj, edge_dist, edge_misori, mask)
        for layer in self.gat:
            h = layer(h, mask, edge_index, edge_attr, edge_mask)
        h = self.tr(h, src_key_padding_mask=~mask)
        h = h * mask.unsqueeze(-1).to(h.dtype)
        h_max = h.masked_fill(~mask.unsqueeze(-1), -1e9).max(dim=1).values
        h_full_pool = (h * mask.unsqueeze(-1).to(h.dtype)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
        coarse_float = mask_coarse.unsqueeze(-1).to(h.dtype)
        coarse_count = mask_coarse.sum(dim=1, keepdim=True).float().clamp_min(1)
        h_coarse_pool = (h * coarse_float).sum(dim=1) / coarse_count
        cnt = (mask.sum(dim=1, keepdim=True).to(h.dtype) / float(self.cfg.nmax)).clamp(0.0, 1.0)
        cemb = self.count_mlp(cnt)
        z_full = self.out(torch.cat([h_max, h_full_pool, cemb], dim=-1))
        z_coarse_aux = self.coarse_latent_head(h_coarse_pool)
        z_coarse_pred = self.coarse_projector(z_full)
        assert z_full.shape == (B, self.cfg.latent_dim)
        if torch.isnan(z_full).any():
            raise RuntimeError("NaN detected")
        if torch.isnan(z_coarse_aux).any() or torch.isnan(z_coarse_pred).any():
            raise RuntimeError("NaN detected in coarse latents")
        return z_full, z_coarse_aux, z_coarse_pred
 
 
class MLPDecoder(nn.Module):
    """Direct MLP decoder: z concatenated with unique per-slot seed -> particle predictions.
    z directly determines every output. No competitive attention bottleneck."""
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.seeds = nn.Parameter(torch.randn(cfg.nmax, cfg.d_hidden) * 0.1)
        d_in = cfg.latent_dim + cfg.d_hidden
        self.mlp_body = nn.Sequential(
            nn.Linear(d_in, cfg.d_hidden * 2), nn.ReLU(),
            nn.LayerNorm(cfg.d_hidden * 2),
            nn.Linear(cfg.d_hidden * 2, cfg.d_hidden * 2), nn.ReLU(),
            nn.Linear(cfg.d_hidden * 2, cfg.d_hidden), nn.ReLU(),
        )
        self.mlp_head = nn.Linear(cfg.d_hidden, 14)

    def forward(self, z: torch.Tensor, N: torch.Tensor):
        B = z.shape[0]
        z_exp = z.unsqueeze(1).expand(B, self.cfg.nmax, -1)
        seeds = self.seeds.unsqueeze(0).expand(B, -1, -1)
        h = self.mlp_body(torch.cat([z_exp, seeds], dim=-1))  # (B, Nmax, d_hidden)
        raw = self.mlp_head(h)
        xyz = raw[..., 0:3]
        logse = torch.clamp(raw[..., 3:7], min=-4.0, max=2.0)  # prevents size explosion
        rot6d = raw[..., 7:13]
        conf_logit = raw[..., 13]
        R = rot6d_to_rotmat(rot6d)
        q = rotmat_to_quat_xyzw(R)
        q = quat_normalize_xyzw_torch(q)
        q = quat_canonicalize_xyzw_torch(q)
        pred = torch.cat([xyz, logse, q], dim=-1)
        conf = torch.sigmoid(conf_logit)
        idx = torch.arange(self.cfg.nmax, device=z.device).unsqueeze(0)
        output_mask = idx < N.unsqueeze(1)
        assert pred.shape == (B, self.cfg.nmax, 11)
        if torch.isnan(pred).any() or torch.isnan(conf).any() or torch.isnan(conf_logit).any():
            raise RuntimeError("NaN detected")
        return pred, conf, conf_logit, output_mask, h


class DecoderMessagePassing(nn.Module):
    """
    One round of message passing among decoded nodes.
    Breaks slot independence: each slot sees its k nearest decoded neighbors
    and updates its hidden state before final output projection.
    """
    def __init__(self, d_hidden: int, k: int = 12):
        super().__init__()
        self.k = k
        self.msg_mlp = nn.Sequential(
            nn.Linear(d_hidden * 2 + 4, d_hidden), nn.ReLU(),
            nn.Linear(d_hidden, d_hidden),
        )
        self.update_norm = nn.LayerNorm(d_hidden)

    def forward(self, h: torch.Tensor, xyz: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        # h:   (B, Nmax, d_hidden)
        # xyz: (B, Nmax, 3)
        # mask: (B, Nmax) bool
        B, N, D = h.shape
        h_out = h.clone()
        k = min(self.k, N - 1)
        with torch.no_grad():
            dist_mat = torch.cdist(xyz, xyz)  # (B, N, N)
            pair_valid = mask.unsqueeze(2) & mask.unsqueeze(1)
            dist_mat = dist_mat.masked_fill(~pair_valid, 1e9)
            dist_mat.diagonal(dim1=1, dim2=2).fill_(1e9)
            knn_idx = dist_mat.topk(k, dim=2, largest=False).indices
        for b in range(B):
            valid = mask[b]
            valid_ids = torch.where(valid)[0]
            if valid_ids.numel() < 2:
                continue
            for i in valid_ids.tolist():
                nbrs = knn_idx[b, i]
                nbrs = nbrs[valid[nbrs]]
                if nbrs.numel() == 0:
                    continue
                delta = xyz[b, nbrs] - xyz[b, i].unsqueeze(0)
                dist = torch.norm(delta, dim=-1, keepdim=True)
                hi_exp = h[b, i].unsqueeze(0).expand(nbrs.shape[0], -1)
                msg_in = torch.cat([hi_exp, h[b, nbrs], delta, dist], dim=-1)
                msgs = self.msg_mlp(msg_in).mean(dim=0)
                h_out[b, i] = self.update_norm(h[b, i] + msgs)
        if torch.isnan(h_out).any():
            raise RuntimeError("NaN in DecoderMessagePassing")
        return h_out


class EdgeDecoderHead(nn.Module):
    """
    GAE-style edge decoder using learned node hidden states.
    Trained with positive and sampled negative edges.
    More expressive than distance-threshold adjacency prediction.
    """
    def __init__(self, d_hidden: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(d_hidden * 2 + 4, d_hidden), nn.ReLU(),
            nn.Linear(d_hidden, 1),
        )

    def forward(self, hi: torch.Tensor, hj: torch.Tensor,
                delta_xyz: torch.Tensor, dist: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([hi, hj, delta_xyz, dist], dim=-1)
        return self.mlp(inp).squeeze(-1)


# Direct MLP decoder — replaces slot attention
# Kept as alias so ParticleAssemblyAE references work unchanged
SlotAttentionDecoder = MLPDecoder


class CountHead(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(cfg.latent_dim, 128), nn.ReLU(), nn.Linear(128, cfg.n_count_bins))
 
    def forward(self, z):
        return self.mlp(z)
 
 
class ParticleAssemblyAE(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.encoder = ParticleGraphEncoder(cfg)
        self.decoder = SlotAttentionDecoder(cfg)
        self.decoder_mp = DecoderMessagePassing(cfg.d_hidden)
        self.edge_head = EdgeDecoderHead(cfg.d_hidden)
        self.count_head = CountHead(cfg)
 
    def forward(self, x_pad, mask, adj, edge_dist, edge_misori, mask_coarse):
        z_full, z_coarse_aux, z_coarse_pred = self.encoder(x_pad, mask, adj, edge_dist, edge_misori, mask_coarse)
        count_logits = self.count_head(z_full)
        N = mask.sum(dim=1).long().clamp(1, self.cfg.nmax)
        pred_init, conf, conf_logit, output_mask, h = self.decoder(z_full, N)

        # Refine hidden states with one round of decoded-graph message passing
        xyz_prov = pred_init[..., 0:3]
        h_refined = self.decoder_mp(h, xyz_prov, mask)

        # Recompute raw outputs from refined hidden states
        raw_refined = self.decoder.mlp_head(h_refined)
        xyz_r = raw_refined[..., 0:3]
        logse_r = torch.clamp(raw_refined[..., 3:7], min=-4.0, max=2.0)
        rot6d_r = raw_refined[..., 7:13]
        conf_logit_r = raw_refined[..., 13]
        from torch.nn.functional import normalize as F_normalize
        R_r = rot6d_to_rotmat(rot6d_r)
        q_r = rotmat_to_quat_xyzw(R_r)
        q_r = quat_normalize_xyzw_torch(q_r)
        q_r = quat_canonicalize_xyzw_torch(q_r)
        pred = torch.cat([xyz_r, logse_r, q_r], dim=-1)
        conf = torch.sigmoid(conf_logit_r)
        conf_logit = conf_logit_r

        if torch.isnan(pred).any():
            raise RuntimeError("NaN in refined decoder output")

        return pred, conf, conf_logit, count_logits, z_full, z_coarse_aux, z_coarse_pred, h_refined
 
    @torch.no_grad()
    def decode(self, z, N=None):
        if N is None:
            count_logits = self.count_head(z)
            N = count_logits.argmax(dim=1).clamp(1, self.cfg.nmax)
        pred, conf, conf_logit, output_mask, _ = self.decoder(z, N.long())
        # Apply output mask only at inference so generated path
        # reflects predicted count while training remains unmasked
        pred = pred * output_mask.unsqueeze(-1).to(pred.dtype)
        conf = conf * output_mask.to(conf.dtype)
        return pred, conf
 
 
def hungarian_match(pp, tt):
    """
    Globally optimal assignment of predicted slots to target particles.
    Uses rectangular Hungarian matching with composite cost: position + log-scale + log-extent.
    Returns matched_pred, matched_tgt, unmatched.
    """
    Np = pp.shape[0]
    Nt = tt.shape[0]

    px_xyz = pp[:, 0:3]
    tx_xyz = tt[:, 0:3]
    px_logse = pp[:, 3:7]
    tx_logse = tt[:, 3:7]

    cost_pos = torch.cdist(px_xyz, tx_xyz)
    cost_size = torch.cdist(px_logse[:, 0:1], tx_logse[:, 0:1])
    cost_shape = torch.cdist(px_logse[:, 1:4], tx_logse[:, 1:4])
    cost = cost_pos + 0.25 * cost_size + 0.10 * cost_shape
    cost_np = cost.detach().cpu().numpy()

    row_ind, col_ind = linear_sum_assignment(cost_np)

    matched_pred = list(row_ind)
    matched_tgt = list(col_ind)
    unmatched = [i for i in range(Np) if i not in set(matched_pred)]
    return matched_pred, matched_tgt, unmatched
 
 
def compute_assembly_loss(pred, conf, conf_logit, count_logits,
                          x_pad, mask, adj, epoch, device,
                          decoder_h, edge_head):
    assert pred.ndim == 3 and pred.shape[-1] == 11
    B, Nmax, _ = pred.shape
    # DIAGNOSTIC: position-only to verify fundamental pipeline
    # Add terms back one at a time after position loss is confirmed decreasing
    W_pos    = 1.0
    W_exist  = 1.0
    W_count  = 0.0
    W_size   = 1.0   # re-enabled: prevents logse explosion
    W_shape  = 1.0   # re-enabled: prevents logse explosion
    W_rot    = 0.0
    W_overlap= 0.3   # re-enabled: prevents gigantic particle shortcut
    W_spread = 0.0
    W_graph  = 0.3
 
    totals = {k: torch.zeros((), device=device) for k in ["loss", "pos", "exist", "count", "size", "shape", "rot", "overlap", "spread", "graph", "centroid"]}
    valid_samples = 0
    for b in range(B):
        tgt_idx = torch.nonzero(mask[b], as_tuple=False).squeeze(1)
        Nt = int(tgt_idx.numel())
        if Nt <= 0:
            continue
        valid_samples += 1
        pp = pred[b]
        tt = x_pad[b, tgt_idx, :]
        mp, mt, um = hungarian_match(pp, tt)
        mp = torch.tensor(mp, device=device, dtype=torch.long)
        mt = torch.tensor(mt, device=device, dtype=torch.long)
        um = torch.tensor(um, device=device, dtype=torch.long)
 
        pxyz_m = pp[mp, 0:3]
        txyz_m = tt[mt, 0:3]
        plogse_m = pp[mp, 3:7]
        tlogse_m = tt[mt, 3:7]
        pquat_m = pp[mp, 7:11]
        tquat_m = tt[mt, 7:11]
        denom = float(max(Nt, 1))
 
        if Nt > 1:
            spatial_scale = txyz_m.std().clamp_min(1e-6)
        else:
            spatial_scale = torch.tensor(1.0, device=device, dtype=txyz_m.dtype)
        pxyz_n = pxyz_m / spatial_scale
        txyz_n = txyz_m / spatial_scale
        L_pos = F.l1_loss(pxyz_n, txyz_n, reduction="sum") / denom
        # Existence and spread always supervise the same slots as position
        # For epochs < 50: use matched slots (mp) as the active set
        # For epochs >= 50: same — matched slots remain the target
        # This ensures geometry, confidence, and spread gradients are coordinated
        exist_tgt = torch.zeros((Nmax,), device=device)
        exist_tgt[mp] = 1.0
        active_idx = mp
        active_xyz = pred[b, active_idx, 0:3]
        if active_xyz.shape[0] > 1:
            per_axis_std = active_xyz.std(dim=0)        # (3,) std per x, y, z
            min_axis_std = per_axis_std.min()            # worst axis — prevents diagonal solution
            L_spread = torch.relu(0.3 - min_axis_std)   # force spread in all three dimensions
        else:
            L_spread = pred.new_zeros(())
 
        pos_weight_exist = torch.tensor([10.0], device=device, dtype=pred.dtype)
        L_exist = F.binary_cross_entropy_with_logits(
            conf_logit[b],
            exist_tgt,
            pos_weight=pos_weight_exist,
            reduction="sum"
        ) / float(Nmax)
        cls_tgt = torch.tensor([Nt], device=device, dtype=torch.long)
        L_count = F.cross_entropy(count_logits[b:b + 1], cls_tgt)
        L_size = F.l1_loss(plogse_m[:, 0:1], tlogse_m[:, 0:1], reduction="sum") / denom
        pshape = plogse_m[:, 1:4] - plogse_m[:, 1:4].mean(dim=-1, keepdim=True)
        tshape = tlogse_m[:, 1:4] - tlogse_m[:, 1:4].mean(dim=-1, keepdim=True)
        L_shape = F.l1_loss(pshape, tshape, reduction="sum") / denom
 
        Rp = quat_xyzw_to_rotmat_torch(pquat_m)
        Rt = quat_xyzw_to_rotmat_torch(tquat_m)
        ang = so3_geodesic_angle(Rp, Rt)
        wq = anisotropy_gate_from_se(tlogse_m)
        L_rot = ((ang * wq).sum() / wq.sum().clamp_min(1e-6)) * ramp(epoch, 50, 150, 0, 1)
 
        pred_m_phys = pred[b, mp].clone()
        pred_m_phys[:, 3:7] = torch.exp(pred_m_phys[:, 3:7]).clamp_min(1e-8)
        L_overlap = non_overlap_matched(pred_m_phys)
        L_graph = pred.new_zeros(())
        if mp.shape[0] > 3 and edge_head is not None and decoder_h is not None:
            h_matched = decoder_h[b][mp]
            pos_matched = pxyz_m
            tgt_sub = adj[b][tgt_idx[mt]][:, tgt_idx[mt]].clamp(0, 1)
            pos_pairs = torch.nonzero(tgt_sub > 0, as_tuple=False)
            if pos_pairs.shape[0] > 0:
                ii, jj = pos_pairs[:, 0], pos_pairs[:, 1]
                delta_pos = pos_matched[jj] - pos_matched[ii]
                dist_pos = torch.norm(delta_pos, dim=-1, keepdim=True)
                logits_pos = edge_head(h_matched[ii], h_matched[jj],
                                       delta_pos, dist_pos)
                n_pos = pos_pairs.shape[0]
                Nm = mp.shape[0]
                rand_i = torch.randint(0, Nm, (n_pos * 4,), device=device)
                rand_j = torch.randint(0, Nm, (n_pos * 4,), device=device)
                neg_mask = (tgt_sub[rand_i, rand_j] == 0) & (rand_i != rand_j)
                rand_i = rand_i[neg_mask][:n_pos]
                rand_j = rand_j[neg_mask][:n_pos]
                if rand_i.shape[0] > 0:
                    delta_neg = pos_matched[rand_j] - pos_matched[rand_i]
                    dist_neg = torch.norm(delta_neg, dim=-1, keepdim=True)
                    logits_neg = edge_head(h_matched[rand_i], h_matched[rand_j],
                                           delta_neg, dist_neg)
                    all_logits = torch.cat([logits_pos, logits_neg])
                    all_labels = torch.cat([
                        torch.ones(logits_pos.shape[0], device=device),
                        torch.zeros(logits_neg.shape[0], device=device),
                    ])
                    L_graph = F.binary_cross_entropy_with_logits(
                        all_logits, all_labels, reduction='mean'
                    )
 
        L_centroid = pred.new_zeros(())
        L = (W_pos * L_pos + W_exist * L_exist + W_size * L_size +
             W_shape * L_shape + W_overlap * L_overlap + W_graph * L_graph)
        vals = {"loss": L, "pos": L_pos, "exist": L_exist, "count": L_count, "size": L_size,
                "shape": L_shape, "rot": L_rot, "overlap": L_overlap, "spread": L_spread, "graph": L_graph,
                "centroid": L_centroid}
        for k, v in vals.items():
            if torch.isnan(v).any():
                raise RuntimeError("NaN detected")
            totals[k] += v
 
    if valid_samples == 0:
        return {k: torch.zeros((), device=device) for k in totals}
    return {k: v / valid_samples for k, v in totals.items()}
 
 
 
 
def compute_align_loss(z_coarse_pred, z_coarse_aux):
    return F.mse_loss(z_coarse_pred, z_coarse_aux.detach())
 
@torch.no_grad()
def test_batch(x_pad, mask, adj, edge_dist, edge_misori, mask_coarse, model, device):
    x_pad = x_pad.to(device)
    mask = mask.to(device).bool()
    adj = adj.to(device)
    edge_dist = edge_dist.to(device)
    edge_misori = edge_misori.to(device)
    mask_coarse = mask_coarse.to(device).bool()
    pred_tf, conf_tf, conf_logit, count_logits, z_full, z_coarse_aux, z_coarse_pred, h = model(x_pad, mask, adj, edge_dist, edge_misori, mask_coarse)
    pred_gen, conf_gen = model.decode(z_full, N=None)
    return pred_tf.cpu(), conf_tf.cpu(), pred_gen.cpu(), conf_gen.cpu(), z_full.cpu()
 
 
def train_epoch(model, loader, optimizer, device, epoch):
    model.train()
    sums = np.zeros(12, dtype=np.float64)
    n = 0
    for x_pad, mask, adj, edge_dist, edge_misori, mask_coarse, mask_fine in loader:
        x_pad = x_pad.to(device)
        mask = mask.to(device).bool()
        adj = adj.to(device)
        edge_dist = edge_dist.to(device)
        edge_misori = edge_misori.to(device)
        optimizer.zero_grad(set_to_none=True)
        mask_coarse = mask_coarse.to(device).bool()
        pred, conf, conf_logit, count_logits, z_full, z_coarse_aux, z_coarse_pred, h = model(x_pad, mask, adj, edge_dist, edge_misori, mask_coarse)
        d = compute_assembly_loss(pred, conf, conf_logit, count_logits,
                                  x_pad, mask, adj, epoch, device,
                                  decoder_h=h, edge_head=model.edge_head)
        lambda_align = 0.05
        L_align = compute_align_loss(z_coarse_pred, z_coarse_aux)
        total_loss = d["loss"] + lambda_align * L_align
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        arr = [total_loss, d["pos"], d["exist"], d["count"], d["size"], d["shape"], d["rot"], d["overlap"], L_align, d["spread"], d["graph"], d["centroid"]]
        sums += np.array([float(v.detach().item()) for v in arr])
        n += 1
    vals = sums / max(n, 1)
    return tuple(vals.tolist())
 
 
@torch.no_grad()
def test_epoch(model, loader, device, epoch):
    model.eval()
    sums = np.zeros(12, dtype=np.float64)
    n = 0
    for x_pad, mask, adj, edge_dist, edge_misori, mask_coarse, mask_fine in loader:
        x_pad = x_pad.to(device)
        mask = mask.to(device).bool()
        adj = adj.to(device)
        edge_dist = edge_dist.to(device)
        edge_misori = edge_misori.to(device)
        mask_coarse = mask_coarse.to(device).bool()
        pred, conf, conf_logit, count_logits, z_full, z_coarse_aux, z_coarse_pred, h = model(x_pad, mask, adj, edge_dist, edge_misori, mask_coarse)
        d = compute_assembly_loss(pred, conf, conf_logit, count_logits,
                                  x_pad, mask, adj, epoch, device,
                                  decoder_h=h, edge_head=model.edge_head)
        L_align = compute_align_loss(z_coarse_pred, z_coarse_aux)
        lambda_align = 0.05
        total_loss = d["loss"] + lambda_align * L_align
        arr = [total_loss, d["pos"], d["exist"], d["count"], d["size"], d["shape"], d["rot"], d["overlap"], L_align, d["spread"], d["graph"], d["centroid"]]
        sums += np.array([float(v.detach().item()) for v in arr])
        n += 1
    vals = sums / max(n, 1)
    return tuple(vals.tolist())
 
 
@dataclass
class Config:
    large_scale_threshold: float = 50.0
    batch_size: int = 32
    epochs: int = 600
    lr: float = 3e-4
    weight_decay: float = 1e-4
    patience: int = 400
 
    nmax: int = 250
    dq: int = 64
    latent_dim: int = 256
    n_gat_layers: int = 2
    d_hidden: int = 128
    n_slot_iters: int = 4
    n_count_bins: int = 251
    max_train_samples: int = 5000  # None = full dataset
    max_test_samples: int = 2000  # None = full dataset
 
    cluster_path: str = "superresdata_g/kmeans_clusters_ALL.npz"
    seed: int = 0
 
    save_results: bool = True
    output_folder: str = "AE_output_fullPC_{latent}latent_graph/"
    model_path: str = "AE_fullGraph_{latent}latent/saved_model.pth"
 
 
def build_training_array(cfg: Config):
    _data = np.load(cfg.cluster_path, allow_pickle=True)
    raw_train = _data["train"]
    raw_test = _data["test"]
    if cfg.max_train_samples is not None:
        raw_train = raw_train[:int(cfg.max_train_samples)]
    if cfg.max_test_samples is not None:
        raw_test = raw_test[:int(cfg.max_test_samples)]
    
    pc_train, train_meta = [], []
    for sample in list(raw_train):
        c = sample["cluster_all"]
        g = sample["graph"]
        xyz = np.asarray(c["pos"], dtype=np.float32)
        scale_v = np.asarray(c["scale"], dtype=np.float32).reshape(-1, 1)
        extent = np.asarray(c["extent"], dtype=np.float32)
        quat = np.asarray(c["orient_quat"], dtype=np.float32)
        N = xyz.shape[0]
        assert xyz.shape[0] == scale_v.shape[0] == extent.shape[0] == quat.shape[0], "Feature length mismatch in train sample"
        pc = np.concatenate([xyz, scale_v, extent, quat], axis=1)
        adj_matrix = np.asarray(g["adj_matrix"], dtype=np.float32)
        edge_distance = np.asarray(g["edge_distance"], dtype=np.float32)
        edge_misorientation = np.asarray(g["edge_misorientation"], dtype=np.float32)
        assert adj_matrix.shape == (N, N), "adj_matrix shape mismatch in train sample"
        assert edge_distance.shape == (N, N), "edge_distance shape mismatch in train sample"
        assert edge_misorientation.shape == (N, N), "edge_misorientation shape mismatch in train sample"
        is_large = np.asarray(c["is_large"], dtype=np.float32)
        assert is_large.shape[0] == N, "is_large length mismatch in train sample"
        mask_coarse = (is_large > 0.5).astype(np.bool_)
        mask_fine = (~mask_coarse).astype(np.bool_)
        pc_norm, center, scale, _, _ = center_point_cloud(pc.astype(np.float32), cfg.large_scale_threshold)
        pc_train.append((
            pc_norm,
            adj_matrix,
            edge_distance,
            edge_misorientation,
            mask_coarse,
            mask_fine,
        ))
        train_meta.append((center, scale))
    max_n_train = max(len(s[0]) for s in pc_train)
    if max_n_train > cfg.nmax:
        raise RuntimeError(
            f"Train set contains sample with {max_n_train} particles "
            f"but nmax={cfg.nmax}. Increase nmax and n_count_bins."
        )
 
    pc_test, test_meta = [], []
    for sample in list(raw_test):
        c = sample["cluster_all"]
        g = sample["graph"]
        xyz = np.asarray(c["pos"], dtype=np.float32)
        scale_v = np.asarray(c["scale"], dtype=np.float32).reshape(-1, 1)
        extent = np.asarray(c["extent"], dtype=np.float32)
        quat = np.asarray(c["orient_quat"], dtype=np.float32)
        N = xyz.shape[0]
        assert xyz.shape[0] == scale_v.shape[0] == extent.shape[0] == quat.shape[0], "Feature length mismatch in test sample"
        pc = np.concatenate([xyz, scale_v, extent, quat], axis=1)
        adj_matrix = np.asarray(g["adj_matrix"], dtype=np.float32)
        edge_distance = np.asarray(g["edge_distance"], dtype=np.float32)
        edge_misorientation = np.asarray(g["edge_misorientation"], dtype=np.float32)
        assert adj_matrix.shape == (N, N), "adj_matrix shape mismatch in test sample"
        assert edge_distance.shape == (N, N), "edge_distance shape mismatch in test sample"
        assert edge_misorientation.shape == (N, N), "edge_misorientation shape mismatch in test sample"
        is_large = np.asarray(c["is_large"], dtype=np.float32)
        assert is_large.shape[0] == N, "is_large length mismatch in test sample"
        mask_coarse = (is_large > 0.5).astype(np.bool_)
        mask_fine = (~mask_coarse).astype(np.bool_)
        pc_norm, center, scale, _, _ = center_point_cloud(pc.astype(np.float32), cfg.large_scale_threshold)
        pc_test.append((
            pc_norm,
            adj_matrix,
            edge_distance,
            edge_misorientation,
            mask_coarse,
            mask_fine,
        ))
        test_meta.append((center, scale))
 
    max_n_test = max(len(s[0]) for s in pc_test)
    if max_n_test > cfg.nmax:
        raise RuntimeError(
            f"Test set contains sample with {max_n_test} particles "
            f"but nmax={cfg.nmax}. Increase nmax and n_count_bins."
        )
 
    rng = np.random.default_rng(cfg.seed)
    n_verify = min(10, len(pc_train))
    if n_verify > 0:
        verify_idx = rng.choice(len(pc_train), size=n_verify, replace=False)
        pc_verify = [pc_train[i] for i in verify_idx]
        verify_meta = [train_meta[i] for i in verify_idx]
    else:
        pc_verify = []
        verify_meta = []
    return pc_train, pc_test, pc_verify, train_meta, test_meta, verify_meta
 
 
def ensure_dir_for_file(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
 
 
def validate_forward_pass(cfg, device):
    model = ParticleAssemblyAE(cfg).to(device)
    B, N = 2, cfg.nmax
    x = torch.zeros((B, N, 11), device=device)
    x[..., 3:7] = torch.clamp(torch.randn((B, N, 4), device=device), -3, 3)
    q = torch.randn((B, N, 4), device=device)
    x[..., 7:11] = quat_normalize_xyzw_torch(q)
    mask = torch.zeros((B, N), dtype=torch.bool, device=device)
    mask[0, : min(10, N)] = True
    mask[1, : min(7, N)] = True
    adj = (torch.rand(B, N, N, device=device) > 0.85).float()
    edge_dist = torch.rand(B, N, N, device=device)
    edge_misori = torch.rand(B, N, N, device=device)
    adj = adj * (1 - torch.eye(N, device=device))
    mask_pair = mask.unsqueeze(2) & mask.unsqueeze(1)
    adj = adj * mask_pair
    edge_dist = edge_dist * mask_pair
    edge_misori = edge_misori * mask_pair
 
    mask_coarse = mask & (torch.rand(B, N, device=device) > 0.5)
    pred, conf, conf_logit, count_logits, z_full, z_coarse_aux, z_coarse_pred, h = model(x, mask, adj, edge_dist, edge_misori, mask_coarse)
    assert pred.shape == (B, N, 11)
    assert conf.shape == (B, N)
    assert count_logits.shape == (B, cfg.n_count_bins)
    assert z_full.shape == (B, cfg.latent_dim)
    if torch.isnan(pred).any() or torch.isnan(conf).any() or torch.isnan(count_logits).any() or torch.isnan(z_full).any() or torch.isnan(z_coarse_aux).any() or torch.isnan(z_coarse_pred).any():
        raise RuntimeError("NaN detected")
    d = compute_assembly_loss(pred, conf, conf_logit, count_logits,
                              x, mask, adj, 0, device,
                              decoder_h=h, edge_head=model.edge_head)
    d["loss"].backward()
    has_grad = any(p.grad is not None for p in model.parameters() if p.requires_grad)
    assert has_grad
 
 
def main():
    cfg = Config()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    print("CUDA available:", torch.cuda.is_available())
 
    validate_forward_pass(cfg, device)
 
    pc_train, pc_test, pc_verify, train_meta, test_meta, verify_meta = build_training_array(cfg)
    
    # ----------------------------
    # Dataset summary
    # ----------------------------
    def _node_counts(samples):
        return np.array([len(s[0]) for s in samples], dtype=np.int32)
 
    train_counts = _node_counts(pc_train)
    test_counts = _node_counts(pc_test)
    all_counts = np.concatenate([train_counts, test_counts], axis=0)
 
    print("\n=== DATASET SUMMARY ===")
    print(f"Total samples used: {len(pc_train) + len(pc_test)}")
    print(f"Train samples:      {len(pc_train)}")
    print(f"Test samples:       {len(pc_test)}")
    print(f"Verify samples:     {len(pc_verify)}")
    print("")
    print(
        f"Train nodes/graph: min={train_counts.min()} "
        f"max={train_counts.max()} mean={train_counts.mean():.2f}"
    )
    print(
        f"Test  nodes/graph: min={test_counts.min()} "
        f"max={test_counts.max()} mean={test_counts.mean():.2f}"
    )
    print(
        f"All   nodes/graph: min={all_counts.min()} "
        f"max={all_counts.max()} mean={all_counts.mean():.2f}"
    )
    print("=======================\n")
    
    output_folder = cfg.output_folder.format(latent=cfg.latent_dim)
    model_path = cfg.model_path.format(latent=cfg.latent_dim)
    ensure_dir_for_file(model_path)
    os.makedirs(output_folder, exist_ok=True)
 
    collate_fn = make_collate_varlen(cfg.nmax)
    train_loader = DataLoader(ReadDatasetVarLen(pc_train), batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_fn)
    test_loader = DataLoader(ReadDatasetVarLen(pc_test), batch_size=cfg.batch_size, shuffle=False, collate_fn=collate_fn)
 
    if len(pc_verify) > 0:
        verify_bs = min(cfg.batch_size, len(pc_verify))
        fixed_loader = DataLoader(ReadDatasetVarLen(pc_verify), batch_size=verify_bs, shuffle=False, collate_fn=collate_fn)
        fixed_x, fixed_mask, fixed_adj, fixed_edge_dist, fixed_edge_misori, fixed_mask_coarse, fixed_mask_fine = next(iter(fixed_loader))
        fixed_x = fixed_x.to(device)
        fixed_mask = fixed_mask.to(device).bool()
        fixed_adj = fixed_adj.to(device)
        fixed_edge_dist = fixed_edge_dist.to(device)
        fixed_edge_misori = fixed_edge_misori.to(device)
        fixed_mask_coarse = fixed_mask_coarse.to(device).bool()
        fixed_meta = verify_meta[:verify_bs]
    else:
        fixed_x = fixed_mask = fixed_adj = fixed_edge_dist = fixed_edge_misori = fixed_mask_coarse = fixed_meta = None
 
    model = ParticleAssemblyAE(cfg).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=3e-5)
 
    train_tot, train_pos, train_exist, train_count, train_size, train_shape, train_rot, train_overlap, train_align, train_spread, train_graph, train_centroid = ([] for _ in range(12))
    test_tot, test_pos, test_exist, test_count, test_size, test_shape, test_rot, test_overlap, test_align, test_spread, test_graph, test_centroid = ([] for _ in range(12))
 
    best_test = float("inf")
    patience_counter = 0
 
    for epoch in tqdm(range(cfg.epochs)):
        tr = train_epoch(model, train_loader, optimizer, device, epoch)
        te = test_epoch(model, test_loader, device, epoch)
        scheduler.step()
 
        train_tot.append(tr[0]); train_pos.append(tr[1]); train_exist.append(tr[2]); train_count.append(tr[3])
        train_size.append(tr[4]); train_shape.append(tr[5]); train_rot.append(tr[6]); train_overlap.append(tr[7]); train_align.append(tr[8]); train_spread.append(tr[9]); train_graph.append(tr[10]); train_centroid.append(tr[11])
        test_tot.append(te[0]); test_pos.append(te[1]); test_exist.append(te[2]); test_count.append(te[3])
        test_size.append(te[4]); test_shape.append(te[5]); test_rot.append(te[6]); test_overlap.append(te[7]); test_align.append(te[8]); test_spread.append(te[9]); test_graph.append(te[10]); test_centroid.append(te[11])
 
        line = (
            f"Epoch {epoch:04d} | "
            f"Train: total={tr[0]:.4f} pos={tr[1]:.4f} exist={tr[2]:.4f} count={tr[3]:.4f} "
            f"size={tr[4]:.4f} shape={tr[5]:.4f} rot={tr[6]:.4f} overlap={tr[7]:.4f} align={tr[8]:.4f} spread={tr[9]:.4f} graph={tr[10]:.4f} centroid={tr[11]:.4f} | "
            f"Test: total={te[0]:.4f} pos={te[1]:.4f} exist={te[2]:.4f} count={te[3]:.4f} "
            f"size={te[4]:.4f} shape={te[5]:.4f} rot={te[6]:.4f} overlap={te[7]:.4f} align={te[8]:.4f} spread={te[9]:.4f} graph={te[10]:.4f} centroid={te[11]:.4f}"
        )
        print(line)
 
        if te[0] < best_test:
            best_test = te[0]
            patience_counter = 0
            torch.save(model.state_dict(), model_path)
            print("Best model saved to:", model_path)
        else:
            patience_counter += 1
            if patience_counter >= cfg.patience:
                print(f"Early stopping at epoch {epoch}")
                break
 
        if cfg.save_results:
            with open(os.path.join(output_folder, "prints.txt"), "a") as f:
                f.write(line + "\n")
 
            epochs_axis = range(1, len(train_tot) + 1)
            plt.figure(figsize=(9, 6))
            for name, tr_arr, te_arr in [
                ("Total", train_tot, test_tot), ("Pos", train_pos, test_pos), ("Exist", train_exist, test_exist),
                ("Count", train_count, test_count), ("Size", train_size, test_size), ("Shape", train_shape, test_shape),
                ("Rot", train_rot, test_rot), ("Overlap", train_overlap, test_overlap), ("Align", train_align, test_align),
                ("Spread", train_spread, test_spread), ("Graph", train_graph, test_graph),
                ("Centroid", train_centroid, test_centroid),
            ]:
                tr_safe = [max(v, 1e-9) for v in tr_arr]
                te_safe = [max(v, 1e-9) for v in te_arr]
                plt.loglog(epochs_axis, tr_safe, label=f"Train {name}")
                plt.loglog(epochs_axis, te_safe, "--", label=f"Test {name}")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.legend(fontsize=7)
            plt.tight_layout()
            plt.savefig(os.path.join(output_folder, "loss_core.png"))
            plt.close()
 
 
            if fixed_x is not None:
                recon_tf, conf_tf, recon_gen, conf_gen, enc = test_batch(
                    fixed_x,
                    fixed_mask,
                    fixed_adj,
                    fixed_edge_dist,
                    fixed_edge_misori,
                    fixed_mask_coarse,
                    model,
                    device,
                )
 
                # Teacher-forced: honest reconstruction diagnostic while count is disabled
                plot_pc_batch(
                    fixed_x.cpu().numpy(),
                    recon_tf.cpu().numpy(),
                    conf_tf.cpu().numpy(),
                    enc.cpu().numpy(),
                    meta=fixed_meta,
                    mask_valid=fixed_mask.cpu(),
                    fig_count=min(9, fixed_x.shape[0]),
                    top_nt=None,
                    conf_tau=0.2,
                    show=False,
                    save=True,
                    name=os.path.join(output_folder, f"epoch_{epoch:04d}_tf"),
                )
                # Generated: count-head inference path (misleading while W_count=0, kept for reference)
                plot_pc_batch(
                    fixed_x.cpu().numpy(),
                    recon_gen.cpu().numpy(),
                    conf_gen.cpu().numpy(),
                    enc.cpu().numpy(),
                    meta=fixed_meta,
                    mask_valid=fixed_mask.cpu(),
                    fig_count=min(9, fixed_x.shape[0]),
                    top_nt=None,
                    conf_tau=0.2,
                    show=False,
                    save=True,
                    name=os.path.join(output_folder, f"epoch_{epoch:04d}_gen"),
                )
 
 
if __name__ == "__main__":
    main()
