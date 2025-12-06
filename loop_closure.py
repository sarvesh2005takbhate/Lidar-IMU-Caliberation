import os
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import cv2
import open3d as o3d
from scipy.spatial import cKDTree


try:
    from kiss_odometry import find_pointcloud_files
    import icp as custom_icp
except ImportError:
    print("Error: Helper modules not found.")
    sys.exit(1)



INPUT_DIR = "/home/sarvesh/Mr_Project/ouster_Scan/ouster_scan"  
POSE_FILE = "odometry_poses.txt"                 
CACHE_DIR = Path("bev_cache_ncd")
CACHE_DIR.mkdir(exist_ok=True, parents=True)

# 1. Map Accumulation
MAP_ACCUMULATION_DISTANCE = 8.0  

# Reduced voxel size for sharper walls (Paper uses 1.0m for cars)
MAP_VOXEL_SIZE = 0.5

# 2. BEV Projection
BEV_RANGE_M = 100.0  
BEV_RESOLUTION = 0.5  
BEV_SIZE = int((BEV_RANGE_M * 2) / BEV_RESOLUTION)

# CRITICAL: Eye-Level Slice
# Handheld sensor is at Z=0. Floor is ~ -1.5m. Ceiling is ~ +1.5m.
# We slice strictly around Z=0 to remove floor and ceiling artifacts.
BEV_Z_MIN = -0.7
BEV_Z_MAX = 0.7

# 3. ORB Features
ORB_NFEATURES = 3000
ORB_SCALE_FACTOR = 1.2
ORB_NLEVELS = 1        
ORB_RATIO_TEST = 0.80
ORB_MIN_MATCHES = 25   

# 4. Loop Candidates
MIN_LOOP_DISTANCE_M = 15.0 
EXCLUDE_RECENT_FRAMES = 3

# 5. Geometric Verification
RANSAC_INLIER_THRESH_PX = 5.0 
RANSAC_ITERATIONS = 2000 
RANSAC_MIN_INLIERS = 10 

# 6. ICP Verification
ICP_MAX_ERROR_M = 0.6   
ICP_MAX_ITER = 50
ICP_MAX_CORRESPONDENCE = 1.5

LOOP_EDGE_FILE = "loop_edges.npy"
MATCH_VIS_DIR = CACHE_DIR / "matches"
MATCH_VIS_DIR.mkdir(exist_ok=True, parents=True)


def load_poses(filepath: str) -> List[np.ndarray]:
    poses = []
    if not os.path.exists(filepath):
        return poses

    with open(filepath, 'r') as f:
        for ln in f:
            ln = ln.strip()
            if ln == "" or ln.startswith("#"):
                continue

            toks = ln.split()

            # Format 1: timestamp + 3x4 matrix  (13 numbers)
            if len(toks) == 13:
                # toks: [t, r11 r12 r13 r21 r22 r23 r31 r32 r33 tx ty tz]
                vals = list(map(float, toks[1:]))  # skip timestamp
                R = np.array(vals[:9]).reshape(3, 3)
                t = np.array(vals[9:12])
                
                T = np.eye(4)
                T[:3, :3] = R
                T[:3, 3] = t
                poses.append(T)
                continue

            # Format 2: pure 3x4 (KITTI without timestamp) -> 12 numbers
            if len(toks) == 12:
                vals = list(map(float, toks))
                arr = np.array(vals).reshape(3, 4)
                T = np.eye(4)
                T[:3, :] = arr
                poses.append(T)
                continue

            # Format 3: quaternion line: t tx ty tz qx qy qz qw
            if len(toks) >= 8:
                tx, ty, tz = map(float, toks[1:4])
                qx, qy, qz, qw = map(float, toks[4:8])
                from scipy.spatial.transform import Rotation
                Rm = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()

                T = np.eye(4)
                T[:3, :3] = Rm
                T[:3, 3] = [tx, ty, tz]
                poses.append(T)
                continue

            print("⚠ Unknown pose format:", toks)

    return poses

def make_bev_density_image(points: np.ndarray) -> Optional[np.ndarray]:
 
    if points is None or points.shape[0] < 100: return None
    
    # 1. Strict Z-Slice (Eye Level)
    # This mechanically removes the floor and ceiling swirls.
    mask_z = (points[:,2] > BEV_Z_MIN) & (points[:,2] < BEV_Z_MAX)
    pts = points[mask_z]
    
    if pts.shape[0] < 50: return None

    # 2. Projection
    half = BEV_RANGE_M
    x_idx = np.floor((pts[:,0] + half) / BEV_RESOLUTION).astype(np.int32)
    y_idx = np.floor((pts[:,1] + half) / BEV_RESOLUTION).astype(np.int32)

    valid = (x_idx >= 0) & (x_idx < BEV_SIZE) & (y_idx >= 0) & (y_idx < BEV_SIZE)
    x_idx = x_idx[valid]; y_idx = y_idx[valid]
    
    if len(x_idx) < 50: return None

    # 3. Density Accumulation
    density = np.zeros((BEV_SIZE, BEV_SIZE), dtype=np.float32)
    np.add.at(density, (y_idx, x_idx), 1.0)

    # 4. Log Scale (No Dilation)
    max_d = density.max()
    if max_d == 0: return None
    
    img_log = np.log1p(density)
    max_log = img_log.max()
    img_norm = (img_log / max_log * 255.0).astype(np.uint8)
    
    # Flip for visualization
    return np.flipud(img_norm)

def generate_local_map(scan_indices: List[int], file_list: List[str], poses: List[np.ndarray]):
    if len(scan_indices) == 0: return None, None
    base_idx = scan_indices[0]
    T_base = poses[base_idx]; T_base_inv = np.linalg.inv(T_base)
    
    agg = o3d.geometry.PointCloud()
    for idx in scan_indices[::1]: # Process every scan
        try:
            pcd = o3d.io.read_point_cloud(file_list[idx])
            if len(pcd.points) < 10: continue
            pcd.transform(T_base_inv @ poses[idx])
            agg += pcd
        except: continue

    if len(agg.points) == 0: return None, None

    # Voxel Downsample (High Res)
    try:
        ds = agg.voxel_down_sample(voxel_size=MAP_VOXEL_SIZE)
        pts = np.asarray(ds.points, dtype=np.float32)
    except:
        pts = np.asarray(agg.points, dtype=np.float32)
        
    return pts, T_base

def extract_local_maps(file_list: List[str], poses: List[np.ndarray]):
    local_maps = []
    if len(poses) < 2: return local_maps
    N = len(poses); i = 0
    while i < N:
        scan_indices = [i]
        start_pos = poses[i][:3,3]
        j = i + 1
        while j < N:
            dist = np.linalg.norm(poses[j][:3,3] - start_pos)
            scan_indices.append(j)
            if dist >= MAP_ACCUMULATION_DISTANCE: break
            j += 1
        
        pts, base = generate_local_map(scan_indices, file_list, poses)
        if pts is not None and pts.shape[0] > 50:
            local_maps.append({
                'map_points': pts, 'base_pose': base, 
                'start_idx': i, 'end_idx': j
            })
            print(f"Map {len(local_maps)-1}: Scans {i}->{j} ({len(pts)} pts)")
        i = j 
    return local_maps

def compute_orb_features(img: np.ndarray):
    if img is None: return None, None
    try:
        orb = cv2.ORB_create(
            nfeatures=ORB_NFEATURES,
            scaleFactor=ORB_SCALE_FACTOR,
            nlevels=ORB_NLEVELS
        )
        kps, desc = orb.detectAndCompute(img, None)
        return kps, desc
    except: return None, None

def ransac_2d_rigid_transform(kp_q, kp_r, matches):
    if len(matches) < RANSAC_MIN_INLIERS: return None, None
    pts_q = np.float32([kp_q[m.queryIdx].pt for m in matches])
    pts_r = np.float32([kp_r[m.trainIdx].pt for m in matches])
    n = pts_q.shape[0]
    best_inliers = []; best_T = np.eye(3)

    for _ in range(RANSAC_ITERATIONS):
        ids = np.random.choice(n, 2, replace=False)
        A = pts_q[ids]; B = pts_r[ids]
        try:
            A_cent = A.mean(axis=0); B_cent = B.mean(axis=0)
            Am = A - A_cent; Bm = B - B_cent
            H = Am.T @ Bm
            U, S, Vt = np.linalg.svd(H)
            R2 = Vt.T @ U.T
            if np.linalg.det(R2) < 0: Vt[1,:] *= -1; R2 = Vt.T @ U.T
            t2 = B_cent - R2 @ A_cent
            
            dists = np.linalg.norm(((R2 @ pts_q.T).T + t2) - pts_r, axis=1)
            inliers = np.where(dists < RANSAC_INLIER_THRESH_PX)[0]
            if len(inliers) > len(best_inliers):
                best_inliers = inliers
                best_T = np.eye(3); best_T[:2,:2] = R2; best_T[:2,2] = t2
        except: continue

    if len(best_inliers) >= RANSAC_MIN_INLIERS:
        mask = np.zeros(n, dtype=bool); mask[best_inliers] = True
        return best_T, mask
    return None, None

def call_icp_and_get_error(src_pts: np.ndarray, tgt_pts: np.ndarray, init_T: np.ndarray):
    s = np.ascontiguousarray(src_pts.astype(np.float32))
    t = np.ascontiguousarray(tgt_pts.astype(np.float32))
    try:
        if hasattr(custom_icp, "icp_point_to_plane"):
            out = custom_icp.icp_point_to_plane(s, t, max_iterations=ICP_MAX_ITER)
            if isinstance(out, tuple):
                T_res = np.asarray(out[0])
                if len(out) >= 3: return T_res, out[1], float(out[2])
                elif len(out) == 2:
                    tree = cKDTree(t); d, _ = tree.query(out[1], k=1)
                    return T_res, out[1], float(np.mean(d))
    except: pass

    try:
        src_pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(s))
        tgt_pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(t))
        src_pcd.estimate_normals(); tgt_pcd.estimate_normals()
        reg = o3d.pipelines.registration.registration_icp(
            src_pcd, tgt_pcd, ICP_MAX_CORRESPONDENCE, init_T,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=ICP_MAX_ITER)
        )
        T_res = reg.transformation
        aligned = np.asarray(src_pcd.transform(T_res).points)
        tree = cKDTree(t); dists, _ = tree.query(aligned, k=1)
        valid = dists[dists < ICP_MAX_CORRESPONDENCE]
        err = float(np.mean(valid)) if len(valid) > 0 else 999.9
        return T_res, aligned, err
    except: return np.eye(4), s, 999.9

def save_match_vis(img_q, img_r, kq, kr, matches, out_path):
    if img_q is None or img_r is None: return
    vis = cv2.drawMatches(img_q, kq, img_r, kr, matches, None, 
                         flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.imwrite(str(out_path), vis)

def main():
    print(f"Loading poses from {POSE_FILE}...")
    poses = load_poses(POSE_FILE)
    files = sorted(find_pointcloud_files(INPUT_DIR))
    min_len = min(len(poses), len(files))
    poses = poses[:min_len]; files = files[:min_len]

    print("Generating Local Maps (20m accumulation)...")
    local_maps = extract_local_maps(files, poses)

    kf_db = []; loop_edges = []
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

    for i, lm in enumerate(local_maps):
        print(f"\n--- Map {i} / {len(local_maps)-1} ---")
        bev = make_bev_density_image(lm['map_points'])
        if bev is None: kf_db.append(None); continue
        
        cv2.imwrite(str(CACHE_DIR / f"map_{i:03d}.png"), bev)
        kps, desc = compute_orb_features(bev)
        
        if desc is None or len(kps) < ORB_MIN_MATCHES:
            kf_db.append(None); continue
            
        kf_db.append({'idx': i, 'kps': kps, 'desc': desc, 'bev': bev, 
                      'pose': lm['base_pose'], 'map_points': lm['map_points']})
        
        for ref in kf_db[:-1]:
            if ref is None: continue
            dist = np.linalg.norm(lm['base_pose'][:3,3] - ref['pose'][:3,3])
            if dist < MIN_LOOP_DISTANCE_M: continue
            if abs(i - ref['idx']) < EXCLUDE_RECENT_FRAMES: continue
            
            try: matches = bf.knnMatch(desc, ref['desc'], k=2)
            except: continue
            good = [m for m, n in matches if m.distance < ORB_RATIO_TEST * n.distance]
            if len(good) < ORB_MIN_MATCHES: continue

            print(f"  Candidate {ref['idx']}: {len(good)} matches...", end="")
            T2d, mask = ransac_2d_rigid_transform(kps, ref['kps'], good)
            if T2d is None or np.sum(mask) < RANSAC_MIN_INLIERS:
                print(f" Reject")
                continue
            
            print(f" Accept -> ICP...", end="")
            T_icp, _, err = call_icp_and_get_error(lm['map_points'], ref['map_points'], np.eye(4))
            print(f" Err: {err:.3f}m", end="")
            
            if err < ICP_MAX_ERROR_M:
                print(" -> LOOP!")
                # Map LOCAL MAP indices → GLOBAL LIDAR FRAME indices
                src_frame = lm['start_idx']        # actual frame index for local map lm
                tgt_frame = ref['start_idx']       # actual frame index for referenced local map

                loop_edges.append({
                    'src': int(src_frame),
                    'tgt': int(tgt_frame),
                    'T_rel': T_icp,
                    'err': float(err)
                })

                save_match_vis(bev, ref['bev'], kps, ref['kps'], 
                              [good[k] for k in range(len(good)) if mask[k]], 
                              MATCH_VIS_DIR / f"loop_{i}_{ref['idx']}.png")
            else: print(" -> High Error")

    if loop_edges: np.save(LOOP_EDGE_FILE, loop_edges)
    print(f"\nFound {len(loop_edges)} loops.")

if __name__ == "__main__":
    main()
