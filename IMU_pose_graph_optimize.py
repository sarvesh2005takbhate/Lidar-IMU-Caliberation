
import sys
import numpy as np
from copy import deepcopy
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt

EPS_JAC = 1e-6 
def xi_to_pose(xi):
    t = xi[:3]
    rot = R.from_rotvec(xi[3:]).as_matrix()
    T = np.eye(4)
    T[:3, :3] = rot
    T[:3, 3] = t
    return T

def pose_to_xi(T):
    t = T[:3, 3]
    rotvec = R.from_matrix(T[:3, :3]).as_rotvec()
    return np.hstack((t, rotvec))

def invert_T(T):
    Rm = T[:3,:3]; t = T[:3,3]
    Tinv = np.eye(4)
    Tinv[:3,:3] = Rm.T
    Tinv[:3,3] = -Rm.T @ t
    return Tinv

def parse_g2o(path):
    vertices = {}   # id -> 4x4
    edges = []      # list of dict {i,j, t(3), q(4), info(6x6 or 21->6x6), raw_info}
    other_lines = []  # preserve other lines to re-write file (comments etc)

    with open(path, 'r') as f:
        for ln in f:
            ln = ln.strip()
            if ln == "":
                other_lines.append(ln)
                continue
            if ln.startswith("VERTEX_SE3:QUAT"):
                toks = ln.split()
                vid = int(toks[1])
                x = float(toks[2]); y = float(toks[3]); z = float(toks[4])
                qx = float(toks[5]); qy = float(toks[6]); qz = float(toks[7]); qw = float(toks[8])
                Rm = R.from_quat([qx, qy, qz, qw]).as_matrix()
                T = np.eye(4); T[:3,:3] = Rm; T[:3,3] = np.array([x,y,z])
                vertices[vid] = T
            elif ln.startswith("EDGE_SE3:QUAT"):
                toks = ln.split()
                i = int(toks[1]); j = int(toks[2])
                tx = float(toks[3]); ty = float(toks[4]); tz = float(toks[5])
                qx = float(toks[6]); qy = float(toks[7]); qz = float(toks[8]); qw = float(toks[9])
                info_vals = [float(x) for x in toks[10:]] if len(toks) > 10 else []
                if len(info_vals) >= 21:
                    info = np.zeros((6,6))
                    idx = 0
                    for r in range(6):
                        for c in range(r,6):
                            info[r,c] = info_vals[idx]; idx += 1
                    info = info + np.triu(info,1).T
                else:
                    if info_vals:
                        meanv = float(np.mean(info_vals))
                        info = np.eye(6) * meanv
                    else:
                        info = np.eye(6)
                T_ij = np.eye(4)
                T_ij[:3,:3] = R.from_quat([qx,qy,qz,qw]).as_matrix()
                T_ij[:3,3] = np.array([tx,ty,tz])
                edges.append({'i':i, 'j':j, 'T':T_ij, 'info':info, 'raw':ln})
            else:
                other_lines.append(ln)

    ids = sorted(vertices.keys())
    id_map = {vid: idx for idx, vid in enumerate(ids)}  
    inv_id_map = {v:k for k,v in id_map.items()}
    n = len(ids)
    X = [None]*n
    for vid, idx in id_map.items():
        X[idx] = vertices[vid]
    edges_remapped = []
    for e in edges:
        if e['i'] not in id_map or e['j'] not in id_map:
            continue
        edges_remapped.append({
            'i': id_map[e['i']],
            'j': id_map[e['j']],
            'T': e['T'],
            'info': e['info'],
            'raw': e['raw']
        })

    return X, edges_remapped, id_map, inv_id_map, other_lines

def write_g2o_from_vertices(vertices_dense, inv_id_map, other_lines, edges_original_raw, out_path):
    with open(out_path, 'w') as f:
        for ln in other_lines:
            f.write(ln + "\n")
        for idx, T in enumerate(vertices_dense):
            vid = inv_id_map[idx]
            t = T[:3,3]
            q = R.from_matrix(T[:3,:3]).as_quat()  # x,y,z,w
            f.write(f"VERTEX_SE3:QUAT {vid} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}\n")
        f.write("\n# Original edges (raw)\n")
        for ln in edges_original_raw:
            f.write(ln + "\n")


def residual_error(xi_vec, xj_vec, T_meas):
    Ti = xi_to_pose(xi_vec)
    Tj = xi_to_pose(xj_vec)
    pred = invert_T(Ti) @ Tj
    err_T = invert_T(T_meas) @ pred
    err_xi = pose_to_xi(err_T)
    return err_xi  # 6-vector

def numerical_jacobians(xi_vec, xj_vec, T_meas):
    e0 = residual_error(xi_vec, xj_vec, T_meas)
    J_i = np.zeros((6,6))
    J_j = np.zeros((6,6))
    for k in range(6):
        eps = np.zeros(6); eps[k] = EPS_JAC
        e_pi = residual_error(xi_vec + eps, xj_vec, T_meas)
        J_i[:,k] = (e_pi - e0) / EPS_JAC
        e_pj = residual_error(xi_vec, xj_vec + eps, T_meas)
        J_j[:,k] = (e_pj - e0) / EPS_JAC
    return e0, J_i, J_j

def optimize(vertices, edges, iters=30, huber_delta=1.0):
  
    n = len(vertices)
    x = np.array([pose_to_xi(T) for T in vertices])  # (n,6)
    for it in range(iters):
        H = np.zeros((6*n, 6*n))
        b = np.zeros((6*n,))
        chi2 = 0.0

        for e in edges:
            i = e['i']; j = e['j']
            T_meas = e['T']; Info = e['info']
            xi = x[i]; xj = x[j]
            e0, Ji, Jj = numerical_jacobians(xi, xj, T_meas)

            err_norm = np.linalg.norm(e0)
            if err_norm <= huber_delta:
                w = 1.0
            else:
                w = huber_delta / err_norm

            Info_w = w * Info

            
            JiT_Info = Ji.T @ Info_w
            JjT_Info = Jj.T @ Info_w

            Hii = JiT_Info @ Ji
            Hij = JiT_Info @ Jj
            Hjj = JjT_Info @ Jj

            bi = - JiT_Info @ e0
            bj = - JjT_Info @ e0

            H[6*i:6*i+6, 6*i:6*i+6] += Hii
            H[6*i:6*i+6, 6*j:6*j+6] += Hij
            H[6*j:6*j+6, 6*i:6*i+6] += Hij.T
            H[6*j:6*j+6, 6*j:6*j+6] += Hjj

            b[6*i:6*i+6] += bi
            b[6*j:6*j+6] += bj

            chi2 += float(e0.T @ (Info @ e0))

        H[0:6, 0:6] += np.eye(6) * 1e9

        try:
            dx = np.linalg.solve(H, b)
        except np.linalg.LinAlgError:
            print("Linear system singular on iteration", it)
            break

        x += dx.reshape(n, 6)

        update_norm = np.linalg.norm(dx)
        print(f"Iter {it+1}/{iters} | chi2 {chi2:.6e} | update_norm {update_norm:.6e}")

        if update_norm < 1e-6:
            break

    new_vertices = [xi_to_pose(xi) for xi in x]
    return new_vertices

def plot_before_after(before, after, title="IMU PGO"):
    b = np.array([T[:3,3] for T in before])
    a = np.array([T[:3,3] for T in after])
    plt.figure(figsize=(10,8))
    plt.plot(b[:,0], b[:,1], '-b', label='Before', alpha=0.6)
    plt.plot(a[:,0], a[:,1], '-r', label='After', alpha=0.8)
    plt.scatter(b[0,0], b[0,1], c='g', s=80, label='start')
    plt.legend()
    plt.axis('equal')
    plt.title(title)
    plt.grid()
    plt.show()

def main():
    if len(sys.argv) < 3:
        print("Usage: python3 imu_pose_graph_optimize.py input_imu_g2o output_optimized.g2o")
        sys.exit(1)

    inp = sys.argv[1]; outp = sys.argv[2]
    print("Parsing", inp)
    vertices, edges, id_map, inv_id_map, other_lines = parse_g2o(inp)
    print(f"Loaded {len(vertices)} vertices and {len(edges)} edges")

    raw_edge_lines = [e['raw'] for e in edges]

    optimized_vertices = optimize(vertices, edges, iters=30, huber_delta=1.0)

    write_g2o_from_vertices(optimized_vertices, inv_id_map, other_lines, raw_edge_lines, outp)
    print("Wrote optimized g2o to", outp)

    plot_before_after(vertices, optimized_vertices, title=f"IMU PGO: {inp} -> {outp}")

if __name__ == "__main__":

    INPUT_G2O = "imu_pose_graph_with_loops.g2o"

    OUTPUT_G2O = "imu_optimized_pgo.g2o"

    print("Loading IMU pose graph:", INPUT_G2O)
    vertices, edges, id_map, inv_id_map, other_lines = parse_g2o(INPUT_G2O)
    print(f"   Loaded {len(vertices)} vertices, {len(edges)} edges")

    raw_edge_lines = [e['raw'] for e in edges]

    optimized_vertices = optimize(
        vertices,
        edges,
        iters=30,         # you can increase to 50 for more accuracy
        huber_delta=1.0   # robust kernel threshold
    )

    write_g2o_from_vertices(
        optimized_vertices,
        inv_id_map,
        other_lines,
        raw_edge_lines,
        OUTPUT_G2O
    )

    print("\nPlotting Before vs After...")
    plot_before_after(vertices, optimized_vertices, "IMU Pose Graph Optimization")

 

