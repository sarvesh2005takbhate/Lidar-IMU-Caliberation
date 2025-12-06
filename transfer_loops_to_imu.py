#!/usr/bin/env python3


import argparse
import os
import numpy as np
import glob
import re
from pathlib import Path
from scipy.spatial.transform import Rotation as R

MAP_ACCUMULATION_DISTANCE = 20.0
MAP_VOXEL_SIZE = 0.2

def load_loop_edges(path):
    data = np.load(path, allow_pickle=True)
    return list(data)

def parse_pose_file(path):
   
    poses = []
    times = []
    with open(path, 'r') as f:
        for ln in f:
            ln = ln.strip()
            if not ln or ln.startswith('#'):
                continue
            toks = ln.split()
            vals = list(map(float, toks))
            if len(vals) == 12:
                # interpret as: timestamp (or index) + 11? ambiguous; try to detect:
                # If file uses first token as index and then 11 values, handle below.
                # Here we assume format: r11..r33 tx ty tz (12 values) -> no timestamp
                Rm = np.array(vals[0:9]).reshape(3,3)
                t = np.array(vals[9:12])
                T = np.eye(4); T[:3,:3] = Rm; T[:3,3] = t
                poses.append(T); times.append(None)
            elif len(vals) >= 13:
                # first token is timestamp/index, next 12 are 3x4
                tstamp = vals[0]
                Rm = np.array(vals[1:10]).reshape(3,3)
                trans = np.array(vals[10:13])
                T = np.eye(4); T[:3,:3] = Rm; T[:3,3] = trans
                poses.append(T); times.append(float(tstamp))
            elif len(vals) == 8:
                # TUM-style: timestamp tx ty tz qx qy qz qw
                tstamp = vals[0]
                trans = np.array(vals[1:4])
                quat = np.array(vals[4:8])  # qx qy qz qw
                Rm = R.from_quat(quat).as_matrix()
                T = np.eye(4); T[:3,:3] = Rm; T[:3,3] = trans
                poses.append(T); times.append(float(tstamp))
            else:
                # skip unknown formats
                continue

    # Normalize times array: if any None -> return None for times
    if any(t is None for t in times):
        times_arr = None
    else:
        times_arr = np.array(times, dtype=float)
    return poses, times_arr

def get_lidar_timestamp_from_filename(fname):
    nums = re.findall(r'\d+', fname)
    if len(nums) >= 2:
        sec = float(nums[-2]); nsec = float(nums[-1])
        return sec + nsec * 1e-9
    return None

def build_local_map_index_mapping(poses, lidar_files, map_distance=20.0):
    """
    Recreate the mapping that `extract_local_maps` used:
    produce an array map_index -> base_pose_index (index into poses list).
    """
    if len(poses) == 0:
        return []

    N = len(poses)
    mapping = []  # list of dicts with keys: map_idx, start_idx, end_idx, base_idx
    i = 0
    map_idx = 0
    while i < N:
        start_idx = i
        start_pos = poses[i][:3,3]
        j = i + 1
        while j < N:
            dist = np.linalg.norm(poses[j][:3,3] - start_pos)
            j += 1
            if dist >= map_distance:
                break
        end_idx = j-1
        base_idx = start_idx  # in your extract_local_maps you used base = poses[start_idx]
        mapping.append({'map_idx': map_idx, 'start_idx': start_idx, 'end_idx': end_idx, 'base_idx': base_idx})
        map_idx += 1
        i = j
    return mapping

def load_imu_times_from_csv(path):
    import csv
    times = []
    with open(path, 'r') as f:
        rdr = csv.reader(f)
        header = None
        for row in rdr:
            if len(row) == 0: continue
            header = [c.strip().lower() for c in row]; break
    if header is None:
        raise RuntimeError("Empty IMU CSV")
    def find_any(subs):
        for i,t in enumerate(header):
            for s in subs:
                if s in t: return i
        return None
    idx_sec = find_any(['sec','time','timestamp'])
    idx_nsec = find_any(['nsec','nano'])
    times = []
    with open(path,'r') as f:
        rdr = csv.reader(f); next(rdr,None)
        for row in rdr:
            try:
                s = float(row[idx_sec]) if idx_sec is not None else float(row[0])
                ns = float(row[idx_nsec]) if (idx_nsec is not None and row[idx_nsec] != '') else 0.0
                times.append(s + ns*1e-9)
            except:
                continue
    return np.array(times, dtype=float)

def nearest_index(array, value):
    idx = np.searchsorted(array, value)
    if idx == 0: return 0
    if idx >= len(array): return len(array)-1
    left = idx-1; right = idx
    if abs(array[left]-value) <= abs(array[right]-value):
        return left
    return right

def read_extrinsic(path):
    if path is None: return np.eye(4)
    arr = np.loadtxt(path).reshape(4,4)
    return arr

def transform_lidar_rel_to_imu(T_rel_lidar, T_imu_lidar):
    """
    Convert a relative transform given in LiDAR frame into IMU frame using:
       T_rel_imu = X^{-1} * T_rel_lidar * X
    where X = T_imu_lidar (transforms lidar coords to imu coords)
    """
    X = T_imu_lidar
    Xinv = np.linalg.inv(X)
    return Xinv @ T_rel_lidar @ X

def quat_from_rotation(Rm):
    return R.from_matrix(Rm).as_quat()  # x,y,z,w

# ---------- Main transfer function ----------
def transfer_loops_to_imu(
    lidar_pose_file, lidar_scan_dir, loop_file,
    imu_csv, imu_g2o, out_g2o,
    extrinsic_file=None, map_distance=20.0, info_str=None
):
    print("Loading LiDAR poses...")
    poses, pose_times = parse_pose_file(lidar_pose_file)
    if len(poses) == 0:
        raise RuntimeError("No LiDAR poses loaded.")
    print(f"  Loaded {len(poses)} LiDAR poses")

    print("Finding LiDAR files (to match map segmentation)...")
    lidar_files = sorted(glob.glob(os.path.join(lidar_scan_dir, "*")))
    print(f"  Found {len(lidar_files)} files (scans)")

    print("Rebuilding local-map -> base-pose mapping...")
    mapping = build_local_map_index_mapping(poses, lidar_files, map_distance=map_distance)
    print(f"  Reconstructed {len(mapping)} local maps")

    # load loop edges
    print(f"Loading loop edges from {loop_file} ...")
    loops = load_loop_edges(loop_file)
    print(f"  {len(loops)} loop entries")

    # find mapping from local map idx -> base pose index
    map_to_base = {m['map_idx']: m['base_idx'] for m in mapping}

    # Load IMU times (to map lidar base timestamps -> IMU vertex indices)
    print("Loading IMU timestamps...")
    imu_times = load_imu_times_from_csv(imu_csv)
    print(f"  Read {len(imu_times)} IMU timestamps")

    # If poses have timestamps, map them to IMU; otherwise assume pose index ~ timestamp index
    if pose_times is None:
        # fallback: create synthetic timestamps as integer indices
        print("  LiDAR pose file had no timestamps; using integer indices as timestamps")
        pose_times = np.arange(len(poses), dtype=float)

    # Precompute an array of lidar base timestamps for mapping
    base_pose_idx_for_map = []
    base_pose_times = []
    for m in mapping:
        bi = m['base_idx']
        base_pose_idx_for_map.append(bi)
        # if pose_times length matches poses
        if len(pose_times) == len(poses):
            base_pose_times.append(pose_times[bi])
        else:
            base_pose_times.append(float(bi))
    base_pose_idx_for_map = np.array(base_pose_idx_for_map, dtype=int)
    base_pose_times = np.array(base_pose_times, dtype=float)

    # Load extrinsic (IMU <- LiDAR). If not provided assume identity.
    T_imu_lidar = read_extrinsic(extrinsic_file) if extrinsic_file else np.eye(4)
    print(f"Using extrinsic (T_imu_lidar):\n{T_imu_lidar}")

    # Prepare to write new g2o: we will copy imu_g2o vertices/edges then append loop edges
    if not os.path.exists(imu_g2o):
        raise FileNotFoundError(f"IMU g2o file not found: {imu_g2o}")

    with open(imu_g2o, 'r') as f:
        g2o_lines = f.read().splitlines()

    # We'll append edges to the end; but we must know IMU vertex indexing:
    # We assume the IMU g2o uses consecutive vertex ids starting at 0 in the order of integration.
    # For mapping, we map base_pose_times -> nearest imu_times index → this index will be used as vertex id.
    # If your imu g2o uses different ordering (not 0..N-1), provide an imu_vertex_times file mapping vertex id -> time.
    # Map times -> vertex indices (0..N-1)
    imu_vertex_count = None
    # try find max vertex id in file (best-effort)
    for ln in g2o_lines:
        if ln.startswith("VERTEX_SE3:QUAT"):
            parts = ln.split()
            idx = int(parts[1])
            imu_vertex_count = max(imu_vertex_count or 0, idx+1)
    if imu_vertex_count is None:
        # fallback guess: number of IMU timestamps
        imu_vertex_count = len(imu_times)
    print(f"IMU vertex count (detected/assumed): {imu_vertex_count}")

    # Create mapping from base map -> imu vertex id (nearest in time)
    map_to_imu_vertex = {}
    for i_map, t_base in enumerate(base_pose_times):
        imu_idx = nearest_index(imu_times, t_base)
        # clamp to available vertices
        if imu_idx >= imu_vertex_count:
            imu_idx = imu_vertex_count - 1
        map_to_imu_vertex[i_map] = int(imu_idx)

    # Build appended edges
    appended_edges = []
    skipped = 0
    for le in loops:
        # expect dict with 'src','tgt','T_rel'
        src_map = int(le['src'])
        tgt_map = int(le['tgt'])
        if src_map not in map_to_base or tgt_map not in map_to_base:
            skipped += 1
            continue
        src_base_idx = map_to_base[src_map]
        tgt_base_idx = map_to_base[tgt_map]
        # relative transform between LiDAR base frames (T_rel_lidar)
        T_rel_lidar = np.array(le['T_rel'], dtype=float)
        # transform into imu frame
        T_rel_imu = transform_lidar_rel_to_imu(T_rel_lidar, T_imu_lidar)
        Rm = T_rel_imu[:3,:3]; tvec = T_rel_imu[:3,3]
        quat = quat_from_rotation(Rm)  # x,y,z,w

        # map to IMU vertex ids
        imu_vid_src = map_to_imu_vertex.get(src_map, None)
        imu_vid_tgt = map_to_imu_vertex.get(tgt_map, None)
        if imu_vid_src is None or imu_vid_tgt is None:
            skipped += 1
            continue

        # produce EDGE_SE3:QUAT line
        # info matrix (string) - tune this as needed
        info = info_str if info_str is not None else "100 0 0 0 0 0 100 0 0 0 0 100 0 0 0 100 0 0 100 0 100"
        edge_line = f"EDGE_SE3:QUAT {imu_vid_src} {imu_vid_tgt} {tvec[0]:.6f} {tvec[1]:.6f} {tvec[2]:.6f} {quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f} {quat[3]:.6f} {info}"
        appended_edges.append(edge_line)

    print(f"Prepared {len(appended_edges)} edges (skipped {skipped})")

    # Write new g2o file
    with open(out_g2o, 'w') as f:
        for ln in g2o_lines:
            f.write(ln + "\n")
        f.write("\n# Appended LiDAR loop edges (transferred to IMU frame)\n")
        for ln in appended_edges:
            f.write(ln + "\n")

    print(f"Wrote {out_g2o} (original lines + {len(appended_edges)} appended loop edges)")

if __name__ == "__main__":


    LIDAR_POSES_FILE = "odometry_poses.txt"
    
    LIDAR_SCAN_DIR = "/home/sarvesh/Mr_Project/ouster_Scan/ouster_scan"  
    # Folder containing cloud_123456789_987654321.pcd

    LOOP_CLOSURE_FILE = "loop_edges.npy"

    IMU_CSV_FILE = "/home/sarvesh/Mr_Project/Lidar-IMU/IMU_dATA.csv"

    IMU_G2O_FILE = "imu_pose_graph.g2o"

    OUTPUT_G2O_FILE = "imu_pose_graph_with_loops.g2o"

    # OPTIONAL — if you already estimated a rough T_imu_lidar (4×4 matrix)
    EXTRINSIC_FILE = None  # e.g. "/home/.../extrinsic.txt"
    
    # Same MAP_DISTANCE used in your loop-closure script
    MAP_DISTANCE = 20.0  

    # Optional information matrix (None → default strong weights)
    INFO_MATRIX = None  

    transfer_loops_to_imu(
        lidar_pose_file=LIDAR_POSES_FILE,
        lidar_scan_dir=LIDAR_SCAN_DIR,
        loop_file=LOOP_CLOSURE_FILE,
        imu_csv=IMU_CSV_FILE,
        imu_g2o=IMU_G2O_FILE,
        out_g2o=OUTPUT_G2O_FILE,
        extrinsic_file=EXTRINSIC_FILE,
        map_distance=MAP_DISTANCE,
        info_str=INFO_MATRIX
    )

    print(" ✔ Stage 6 complete!")
    print(f"   IMU + LOOP PGO saved to: {OUTPUT_G2O_FILE}")
