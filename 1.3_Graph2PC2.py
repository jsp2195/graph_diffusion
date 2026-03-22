#!/usr/bin/env python3
import os
import argparse
import numpy as np
from typing import Dict, Any, List, Tuple

DEFAULT_SOURCES = {
    "combined": "superresdata/kmeans_clusters_COMBINED.npz",
    "all":      "superresdata/kmeans_clusters_ALL.npz",
    "large":    "superresdata/kmeans_clusters_LARGE.npz",
    "small":    "superresdata/kmeans_clusters_SMALL.npz",
}

LAYER_KEYS = ["cluster_all", "cluster_large", "cluster_small"]


def extract_pc11_from_layer(layer: Dict[str, Any], layer_key: str) -> np.ndarray:
    """
    X = [pos(3), scale(1), extent(3), orient_quat(4)] -> (n,11) float32
    """
    pos = np.asarray(layer["pos"], dtype=np.float32)                      # (n,3)
    scale = np.asarray(layer["scale"], dtype=np.float32).reshape(-1, 1)   # (n,1)
    extent = np.asarray(layer["extent"], dtype=np.float32)                # (n,3)

    quat = layer.get("orient_quat", None)
    if quat is None:
        raise KeyError(f"{layer_key} missing orient_quat")
    quat = np.asarray(quat, dtype=np.float32)                             # (n,4)

    # Shape checks
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"{layer_key}.pos expected (n,3), got {pos.shape}")
    if extent.ndim != 2 or extent.shape[1] != 3:
        raise ValueError(f"{layer_key}.extent expected (n,3), got {extent.shape}")
    if quat.ndim != 2 or quat.shape[1] != 4:
        raise ValueError(f"{layer_key}.orient_quat expected (n,4), got {quat.shape}")
    if scale.shape[0] != pos.shape[0] or extent.shape[0] != pos.shape[0] or quat.shape[0] != pos.shape[0]:
        raise ValueError(
            f"Row mismatch for {layer_key}: pos={pos.shape}, scale={scale.shape}, extent={extent.shape}, quat={quat.shape}"
        )

    X = np.concatenate([pos, scale, extent, quat], axis=1).astype(np.float32)
    if X.shape[1] != 11:
        raise AssertionError(f"Expected 11 features, got {X.shape[1]}")
    return X


def collect_split_strict(data, split_name: str, layer: str) -> Tuple[List[np.ndarray], int]:
    """
    Strict semantics: only use the requested layer. If missing, skip.
    No fallback, no mixing.
    Returns (list_of_pointclouds, skipped_count)
    """
    pcs: List[np.ndarray] = []
    skipped = 0

    if split_name not in data:
        return pcs, skipped

    for s in data[split_name]:
        if layer not in s:
            skipped += 1
            continue
        X = extract_pc11_from_layer(s[layer], layer)
        pcs.append(X)

    return pcs, skipped


def export_layers_from_one_npz(in_path: str, out_dir: str, tag: str, layers: List[str]) -> None:
    if not os.path.exists(in_path):
        raise FileNotFoundError(f"Missing input: {in_path} (cwd={os.getcwd()})")

    os.makedirs(out_dir, exist_ok=True)
    data = np.load(in_path, allow_pickle=True)

    for layer in layers:
        train_pcs, train_skipped = collect_split_strict(data, "train", layer)
        test_pcs, test_skipped = collect_split_strict(data, "test", layer)

        train_path = os.path.join(out_dir, f"{tag}_{layer}_pc11_train.npy")
        test_path = os.path.join(out_dir, f"{tag}_{layer}_pc11_test.npy")

        np.save(train_path, np.array(train_pcs, dtype=object))
        np.save(test_path, np.array(test_pcs, dtype=object))

        print(f"[{tag}] layer={layer}")
        print(f"  train -> {train_path} ({len(train_pcs)} clouds), skipped_missing_layer={train_skipped}")
        print(f"  test  -> {test_path}  ({len(test_pcs)} clouds), skipped_missing_layer={test_skipped}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, required=True)

    # Choose exactly one source NPZ (default combined) OR provide a custom path.
    ap.add_argument(
        "--source",
        choices=list(DEFAULT_SOURCES.keys()),
        default="combined",
        help="Which predefined dataset NPZ to use as the single source.",
    )
    ap.add_argument(
        "--npz",
        type=str,
        default=None,
        help="Optional explicit path to a single .npz (overrides --source).",
    )
    ap.add_argument(
        "--tag",
        type=str,
        default=None,
        help="Output filename prefix. Default: source name (or basename of --npz).",
    )
    ap.add_argument(
        "--layers",
        nargs="+",
        choices=LAYER_KEYS,
        default=LAYER_KEYS,
        help="Which layers to export (default: all three).",
    )

    args = ap.parse_args()

    in_path = args.npz if args.npz is not None else DEFAULT_SOURCES[args.source]
    tag = args.tag if args.tag is not None else (args.source if args.npz is None else os.path.basename(in_path).replace(".npz", ""))

    export_layers_from_one_npz(in_path=in_path, out_dir=args.out_dir, tag=tag, layers=args.layers)


if __name__ == "__main__":
    main()


#python3 1.3_Graph2PC2.py --out_dir pc11_sets















#OLD
#python3 Graph2PC2.py --out_dir pc11_sets --layer cluster_large --fallback
