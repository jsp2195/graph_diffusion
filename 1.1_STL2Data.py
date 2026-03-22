import numpy as np
import os
import glob
from tqdm import tqdm
import point_cloud_utils as pcu
import open3d as o3d
from scipy.spatial.transform import Rotation as R


def normalize_point_cloud(pc):
    centroid = np.mean(pc, axis=0)
    xyz_centered = pc - centroid
    max_distance = np.max(np.linalg.norm(xyz_centered, axis=1))
    xyz_normalized = xyz_centered / max_distance
    return xyz_normalized, max_distance, centroid


def calculate_obb(xyz_normalized):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz_normalized)
    obb = pcd.get_oriented_bounding_box()

    rotation_matrix = np.array(obb.R).copy()  # Make writable
    r = R.from_matrix(rotation_matrix)

    # SciPy quaternion convention: (x, y, z, w)
    quat = r.as_quat()
    extent = obb.extent

    # OBB vector: [qx, qy, qz, qw, ex, ey, ez]
    obb_vector = np.concatenate((quat, extent))
    return obb_vector


def calculate_and_save_obb_open3d(point_clouds, save_path):
    obb_vectors = []

    for points in point_clouds:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points[:, :3])

        obb = pcd.get_oriented_bounding_box()

        rotation_matrix = np.array(obb.R).copy()
        extent = obb.extent

        r = R.from_matrix(rotation_matrix)

        # SciPy quaternion convention: (x, y, z, w)
        quat = r.as_quat()

        obb_vector = np.concatenate((quat, extent))
        obb_vectors.append(obb_vector)

    obb_vectors = np.array(obb_vectors)
    np.save(save_path, obb_vectors)
    print(f"Saved OBB vectors to {save_path}")


# --- Input & Output Paths ---
folder_path = "prill_1_0.25-scale_STLs"
output_dir = "superresdata"
os.makedirs(output_dir, exist_ok=True)

# --- Data Storage ---
scales = []
centroids = []
obb_vectors = []

# --- STL Processing Loop ---
stl_files = sorted(glob.glob(os.path.join(folder_path, '*.stl')))

for stl_file in tqdm(stl_files, desc="Processing STLs"):
    base = os.path.splitext(os.path.basename(stl_file))[0]

    vertices, _, _ = pcu.load_mesh_vnc(stl_file)
    if vertices.shape[0] < 3:
        continue

    xyz_normalized, scale, centroid = normalize_point_cloud(vertices)
    obb_vec = calculate_obb(xyz_normalized)

    scales.append(scale)
    centroids.append(centroid)
    obb_vectors.append(obb_vec)

# --- Sanity Checks ---
assert all(len(v) == 7 for v in obb_vectors), "OBB vector length mismatch (expected 7 = quat(4)+extent(3))"

scales_np = np.array(scales)
centroids_np = np.array(centroids)
obb_vectors_np = np.array(obb_vectors)

assert scales_np.ndim == 1, "Scales array should be 1D"
assert centroids_np.shape[1] == 3, "Centroids should be Nx3"
assert obb_vectors_np.shape[1] == 7, "OBB vectors should be Nx7 (quat+extent)"

# --- Save All Features to superresdata ---
np.save(os.path.join(output_dir, 'scales.npy'), scales_np)
np.save(os.path.join(output_dir, 'centroids.npy'), centroids_np)
np.save(os.path.join(output_dir, 'obb_quat.npy'), obb_vectors_np)

print(f"\n✅ Feature extraction complete. Files saved to: {output_dir}")

# --- Summary Statistics ---
print("\n📊 Feature Summary:")
print(f"Scales     - min: {scales_np.min():.4f}, max: {scales_np.max():.4f}")
print(f"Centroids  - min: {centroids_np.min(axis=0)}, max: {centroids_np.max(axis=0)}")
print(f"OBB Vectors- min: {obb_vectors_np.min(axis=0)}, max: {obb_vectors_np.max(axis=0)}")

