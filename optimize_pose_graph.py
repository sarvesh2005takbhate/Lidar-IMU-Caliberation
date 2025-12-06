#!/usr/bin/env python3
"""
run_lidar_pgo.py

End-to-end: odom (rotation-matrix) + loop edges -> g2o graph -> g2o optimize (external)
-> read optimized graph -> save optimized poses -> plot before vs after.

Usage:
    Edit the paths below (ODOM_FILE, LOOP_FILE). Then run:
        python3 run_lidar_pgo.py

Requirements:
    - numpy, scipy, matplotlib
    - g2o binary in PATH (optional; script will tell you how to run it manually)
"""

import os
import sys
import subprocess
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

# ----------------------------
# USER PATHS (edit these)
# ----------------------------
ODOM_FILE = "odometry_poses.txt"          # input (rotation-matrix format)
LOOP_FILE = "loop_edges.npy"              # input (np.save of list of dicts with 'src','tgt','T_rel')
OUT_GRAPH = "lidar_pose_graph.g2o"        # generated graph
OPT_G2O = "lidar_optimized.g2o"           # optimizer output (produced by g2o)
OUT_OPT_POSES = "lidar_optimized_poses.txt"
OUT_PLOT = "pgo_compare.png"
# ----------------------------


def load_poses_matrix(path):
    """Load timestamp + 3x3 rotation + tx ty tz lines
       Expects lines like:
       <timestamp> r11 r12 r13 r21 r22 r23 r31 r32 r33 tx ty tz
    """
    poses = []
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with open(path, "r") as f:
        for ln in f:
            ln = ln.strip()
            if ln == "" or ln.startswith("#"):
                continue
            toks = ln.split()
            if len(toks) != 13:
                # skip unknown lines
                continue
            vals = list(map(float, toks[1:]))  # skip timestamp
            Rm = np.array(vals[:9]).reshape(3, 3)
            t = np.array(vals[9:12])
            T = np.eye(4)
            T[:3, :3] = Rm
            T[:3, 3] = t
            poses.append(T)
    return poses


def load_loop_edges(path):
    """Load numpy saved loop edges (np.load allow_pickle)
       Expects array/list of dicts with keys 'src','tgt','T_rel' (T_rel is 4x4)
    """
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    data = np.load(path, allow_pickle=True)
    # support .npz where saved under some name
    if isinstance(data, np.lib.npyio.NpzFile):
        # load first array inside
        keys = list(data.keys())
        if len(keys) == 0:
            return []
        data = data[keys[0]]
    edges = list(data)
    # basic validation
    good = []
    for e in edges:
        if not isinstance(e, dict):
            continue
        if "src" in e and "tgt" in e and "T_rel" in e:
            good.append({"src": int(e["src"]), "tgt": int(e["tgt"]), "T_rel": np.array(e["T_rel"])})
    return good


def invert(T):
    Rm = T[:3, :3]
    t = T[:3, 3]
    Tinv = np.eye(4)
    Tinv[:3, :3] = Rm.T
    Tinv[:3, 3] = -Rm.T @ t
    return Tinv


def to_quat(T):
    Rm = T[:3, :3]
    t = T[:3, 3]
    q = Rotation.from_matrix(Rm).as_quat()  # x,y,z,w
    return t, q


def write_g2o_lidar(out_path, poses, loop_edges, info_string=None):
    """Write vertices, odom edges and loop edges to g2o file."""
    if info_string is None:
        # loose diagonal information: translation(100), rotation(100) approx
        info_string = "100 0 0 0 0 0  100 0 0 0 0  100 0 0 0  100 0 0  100 0  100"
        # note: g2o expects 21 numbers (upper-triangular) normally; for simplicity provide diagonal-like numbers
    with open(out_path, "w") as f:
        # vertices
        for i, T in enumerate(poses):
            t, q = to_quat(T)
            f.write(f"VERTEX_SE3:QUAT {i} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} "
                    f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n")
        # odometry edges (i, i+1)
        for i in range(len(poses) - 1):
            T_i = poses[i]
            T_j = poses[i + 1]
            T_ij = invert(T_i) @ T_j
            t, q = to_quat(T_ij)
            f.write(f"EDGE_SE3:QUAT {i} {i+1} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} "
                    f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f} {info_string}\n")
        # loop edges
        for le in loop_edges:
            i = le["src"]; j = le["tgt"]
            Trel = np.array(le["T_rel"])
            t, q = to_quat(Trel)
            f.write(f"EDGE_SE3:QUAT {i} {j} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} "
                    f"{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f} {info_string}\n")

    print("Wrote g2o graph:", out_path)


def run_g2o(input_g2o, output_g2o):
    """Try to call g2o binary. Return True if succeeded."""
    cmd = ["g2o", "-o", output_g2o, input_g2o]
    print("Attempting to run g2o:", " ".join(cmd))
    try:
        res = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        print("g2o finished successfully.")
        return True
    except FileNotFoundError:
        print("g2o binary not found in PATH. Please install g2o and run:")
        print(f"    g2o -o {output_g2o} {input_g2o}")
        return False
    except subprocess.CalledProcessError as exc:
        print("g2o failed. stdout:")
        print(exc.stdout)
        print("stderr:")
        print(exc.stderr)
        print("You can try running the printed command manually to see details.")
        return False


def read_g2o_vertices(path):
    """Read VERTEX_SE3:QUAT entries from g2o file and return ordered list."""
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    poses = {}
    with open(path, "r") as f:
        for ln in f:
            ln = ln.strip()
            if ln.startswith("VERTEX_SE3:QUAT"):
                toks = ln.split()
                idx = int(toks[1])
                tx, ty, tz = map(float, toks[2:5])
                qx, qy, qz, qw = map(float, toks[5:9])
                Rm = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
                T = np.eye(4)
                T[:3, :3] = Rm
                T[:3, 3] = [tx, ty, tz]
                poses[idx] = T
    # ordered list
    ordered = [poses[i] for i in sorted(poses.keys())]
    return ordered


def save_poses_matrix(path, poses):
    """Write rotation-matrix format (timestamp replaced with index)"""
    with open(path, "w") as f:
        f.write("# timestamp r11 r12 r13 r21 r22 r23 r31 r32 r33 tx ty tz\n")
        for i, T in enumerate(poses):
            R = T[:3, :3].reshape(-1)
            t = T[:3, 3]
            vals = list(R) + list(t)
            s = " ".join([f"{v:.6f}" for v in vals])
            f.write(f"{i:06d} {s}\n")
    print("Saved optimized poses to:", path)


def compute_path_stats(poses):
    pts = np.array([T[:3, 3] for T in poses])
    diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total_dist = float(np.sum(diffs))
    displacement = float(np.linalg.norm(pts[-1] - pts[0]))
    return total_dist, displacement


def plot_before_after(odom_poses, opt_poses, save_path=None):
    od = np.array([T[:3, 3] for T in odom_poses])
    op = np.array([T[:3, 3] for T in opt_poses])

    plt.figure(figsize=(12, 10))
    plt.plot(od[:, 0], od[:, 1], '-b', label="Odometry (raw)", alpha=0.6)
    plt.plot(op[:, 0], op[:, 1], '-r', label="Optimized (g2o)", alpha=0.9)
    plt.scatter(od[0, 0], od[0, 1], c='green', s=120, label='Start')
    plt.scatter(od[-1, 0], od[-1, 1], c='black', s=120, label='End')
    plt.legend(fontsize=12)
    plt.xlabel("X (m)")
    plt.ylabel("Y (m)")
    plt.title("LiDAR Pose Graph Optimization: Before vs After")
    plt.axis('equal')
    plt.grid(alpha=0.3)
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print("Saved plot to:", save_path)
    plt.show()


def main():
    print("Loading odometry poses from:", ODOM_FILE)
    odom = load_poses_matrix(ODOM_FILE)
    print("Loaded poses:", len(odom))

    print("Loading loop edges from:", LOOP_FILE)
    loops = load_loop_edges(LOOP_FILE)
    print("Loaded loop edges:", len(loops))

    print("Writing g2o graph to:", OUT_GRAPH)
    write_g2o_lidar(OUT_GRAPH, odom, loops)

    ran = run_g2o(OUT_GRAPH, OPT_G2O)
    if not ran:
        print("\nIf you want the script to continue, please run g2o manually (see above),")
        print(f"then re-run this script or run the next step manually to read {OPT_G2O}.\n")
        return

    print("Reading optimized g2o:", OPT_G2O)
    opt = read_g2o_vertices(OPT_G2O)
    print("Optimized poses read:", len(opt))

    save_poses_matrix(OUT_OPT_POSES, opt)

    td_odom, disp_odom = compute_path_stats(odom)
    td_opt, disp_opt = compute_path_stats(opt)
    print("\nPath stats:")
    print(f"  Raw odometry - total distance: {td_odom:.3f} m | displacement: {disp_odom:.3f} m")
    print(f"  Optimized    - total distance: {td_opt:.3f} m | displacement: {disp_opt:.3f} m")

    plot_before_after(odom, opt, save_path=OUT_PLOT)


if __name__ == "__main__":
    main()
