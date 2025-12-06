import numpy as np
from scipy.spatial.transform import Rotation as R

def load_lidar_poses(path):
    poses = []
    times = []
    with open(path, 'r') as f:
        for ln in f:
            if ln.startswith("#") or len(ln.strip()) == 0:
                continue
            vals = ln.split()
            if len(vals) == 13:
                t = float(vals[0])
                Rm = np.array(vals[1:10], float).reshape(3,3)
                tvec = np.array(vals[10:13], float)
                T = np.eye(4)
                T[:3,:3] = Rm
                T[:3,3] = tvec
                poses.append(T)
                times.append(t)
    return np.array(times), poses


def load_imu_poses(path):
    poses = []
    times = []  # timestamps NOT stored in g2o → use index as pseudo-time
    idx = 0
    with open(path, 'r') as f:
        for ln in f:
            if ln.startswith("VERTEX_SE3:QUAT"):
                v = ln.split()
                tx, ty, tz = map(float, v[2:5])
                qx, qy, qz, qw = map(float, v[5:9])
                Rm = R.from_quat([qx, qy, qz, qw]).as_matrix()
                T = np.eye(4)
                T[:3,:3] = Rm
                T[:3,3] = np.array([tx,ty,tz])
                poses.append(T)
                times.append(idx)   
                idx += 1
    return np.array(times), poses


def invert(T):
    Rm = T[:3,:3]
    t = T[:3,3]
    Tinv = np.eye(4)
    Tinv[:3,:3] = Rm.T
    Tinv[:3,3] = -Rm.T @ t
    return Tinv


def relative_motion(T1, T2):
    return invert(T1) @ T2

def solve_AX_XB(A_list, B_list):
    M = np.zeros((0, 8))

    for A, B in zip(A_list, B_list):
        RA = A[:3,:3]; RB = B[:3,:3]
        qA = R.from_matrix(RA).as_quat()
        qB = R.from_matrix(RB).as_quat()

        QA = np.array([qA[3], qA[0], qA[1], qA[2]])
        QB = np.array([qB[3], qB[0], qB[1], qB[2]])

        row = np.hstack((QA + QB, QA - QB))
        M = np.vstack((M, row))

    _, _, Vt = np.linalg.svd(M)
    v = Vt[-1, :]

    q = v[:4]
    q = q / np.linalg.norm(q)

    Rm = R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()

    C = []
    d = []
    for A, B in zip(A_list, B_list):
        RA = A[:3,:3]; RB = B[:3,:3]
        tA = A[:3,3];  tB = B[:3,3]

        C.append(RA - np.eye(3))
        d.append(tB - Rm @ tA)

    C = np.vstack(C)
    d = np.hstack(d)

    t, *_ = np.linalg.lstsq(C, d, rcond=None)

    X = np.eye(4)
    X[:3,:3] = Rm
    X[:3,3] = t

    return X


if __name__ == "__main__":

    LIDAR_OPT_POSES = "lidar_optimized.txt"
    IMU_OPT_G2O     = "imu_optimized_pgo.g2o"
    OUTPUT_FILE     = "extrinsic_imu_lidar.txt"
    MIN_MOTION = 0.05     
    print("\nLoading optimized LiDAR poses...")
    t_lidar, lidar_poses = load_lidar_poses(LIDAR_OPT_POSES)
    print("Loading optimized IMU poses...")
    t_imu, imu_poses = load_imu_poses(IMU_OPT_G2O)

    N = min(len(lidar_poses), len(imu_poses))
    lidar_poses = lidar_poses[:N]
    imu_poses   = imu_poses[:N]

    A_list = []
    B_list = []

    for k in range(N-1):
        A = relative_motion(lidar_poses[k], lidar_poses[k+1])
        B = relative_motion(imu_poses[k], imu_poses[k+1])

        if np.linalg.norm(A[:3,3]) < MIN_MOTION:
            continue
        if np.linalg.norm(B[:3,3]) < MIN_MOTION:
            continue

        A_list.append(A)
        B_list.append(B)

    print(f"Using {len(A_list)} motion pairs for AX=XB")

    T_imu_lidar = solve_AX_XB(A_list, B_list)

    print("\n================ EXTRINSIC ================")
    print("T_imu_lidar:")
    print(T_imu_lidar)
    print("\nRotation (Euler degrees):")
    print(np.degrees(R.from_matrix(T_imu_lidar[:3,:3]).as_euler('xyz')))
    print("Translation (meters):")
    print(T_imu_lidar[:3,3])
    print("==========================================\n")

    np.savetxt(OUTPUT_FILE, T_imu_lidar.reshape(4,4))
    print(f"Saved extrinsic to {OUTPUT_FILE}\n")
