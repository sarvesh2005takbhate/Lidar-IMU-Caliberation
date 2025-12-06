

import argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
import csv

DEFAULT_IMU = "/home/sarvesh/Mr_Project/Lidar-IMU/IMU_dATA.csv"
DEFAULT_POSES = "odometry_poses.txt"
OUT_DEFAULT = "imu_pose_graph.g2o"

GRAVITY = np.array([0.0, 0.0, -9.81])

# Sensor scale factors (set these to match your CSV units)
ACC_SCALE = 1.0
GYRO_SCALE = 1.0

# Smoothing / ZUPT / thresholds
ACC_LP_ALPHA = 0.15       # low-pass alpha for accel
GYRO_LP_ALPHA = 0.05      # low-pass alpha for gyro
ZUPT_ACC_STD_THRESH = 0.4 # m/s^2
ZUPT_GYRO_THRESH = 0.08   # rad/s
MIN_STATIONARY_COUNT = 5  # frames required to consider stationary
MAX_DT = 0.1              # ignore dt > MAX_DT (s), use fallback

# Integration settings
INIT_ORIENTATION_SAMPLES = 50
DT_FALLBACK = 0.01


# ----------------- STATE ESTIMATOR -----------------
class StateEstimator:
    def __init__(self):
        self.p = np.zeros(3)
        self.v = np.zeros(3)
        self.q = R.from_quat([0, 0, 0, 1])  # x,y,z,w
        self.gyro_bias = np.zeros(3)

        # tuning
        self.alpha_cf = 0.02    # complementary filter gain
        self.zupt_count = 0
        self.acc_lp = None
        self.gyro_lp = None

    def initialize_orientation(self, acc_samples):
        avg_acc = np.mean(acc_samples, axis=0)
        if np.linalg.norm(avg_acc) < 1e-6:
            return
        acc_n = avg_acc / np.linalg.norm(avg_acc)
        # We want body 'up' to be [0,0,1] in world. acc measures gravity direction in body (pointing up due to reaction),
        # ensure mapping aligns measured 'up' to world up.
        z_axis = np.array([0.0, 0.0, 1.0])
        v = np.cross(acc_n, z_axis)
        c = np.dot(acc_n, z_axis)
        if np.linalg.norm(v) < 1e-6:
            # nearly aligned
            self.q = R.from_quat([0, 0, 0, 1])
            return
        angle = np.arccos(np.clip(c, -1.0, 1.0))
        axis = v / np.linalg.norm(v)
        self.q = R.from_rotvec(axis * angle)

    def lowpass(self, prev, new, alpha):
        if prev is None:
            return new.copy()
        return (1.0 - alpha) * prev + alpha * new

    def update(self, dt, acc_raw, gyro_raw):
        # Low-pass raw signals
        self.acc_lp = self.lowpass(self.acc_lp, acc_raw, ACC_LP_ALPHA)
        self.gyro_lp = self.lowpass(self.gyro_lp, gyro_raw, GYRO_LP_ALPHA)

        # Remove estimated gyro bias
        gyro_corr = self.gyro_lp - self.gyro_bias

        # Orientation: integrate gyro
        if dt <= 0:
            dq = R.from_quat([0, 0, 0, 1])
        else:
            dq = R.from_rotvec(gyro_corr * dt)
        q_pred = self.q * dq

        # Complementary tilt correction using accel if near 1g magnitude
        acc_mag = np.linalg.norm(self.acc_lp)
        if acc_mag > 1e-6 and abs(acc_mag - 9.81) < 2.0:
            acc_n = self.acc_lp / acc_mag
            # predicted 'up' in body frame according to q_pred.inv().apply(world_up)
            # world_up is [0,0,1]
            g_body_pred = q_pred.inv().apply(np.array([0.0, 0.0, 1.0]))
            fused = (1.0 - self.alpha_cf) * g_body_pred + self.alpha_cf * acc_n
            fused /= np.linalg.norm(fused)
            # rotation from g_body_pred -> fused
            v = np.cross(g_body_pred, fused)
            s = np.linalg.norm(v)
            c = np.dot(g_body_pred, fused)
            if s > 1e-6:
                axis = v / s
                angle = np.arctan2(s, np.clip(c, -1.0, 1.0))
                dq_corr = R.from_rotvec(axis * angle)
                q_pred = q_pred * dq_corr

        self.q = q_pred

        # Accel to world + gravity removal
        a_world = self.q.apply(self.acc_lp) + GRAVITY

        # Integrate position & velocity (semi-implicit)
        self.p += self.v * dt + 0.5 * a_world * dt * dt
        self.v += a_world * dt

        # Stationary detection for ZUPT & bias update
        # Consider recent gyro magnitude and accel std indirectly via thresholds provided by caller
        return self.p.copy(), self.v.copy(), self.q.as_quat().copy()

    def apply_zupt(self):
        # Hard reset velocity and slowly adapt gyro bias
        self.v[:] = 0.0
        # small bias adaptation is handled externally in this script where stationary samples are available


# ----------------- IO / Parsing -----------------
def read_imu_sec_nsec_csv(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)

    with open(p, 'r') as f:
        rdr = csv.reader(f)
        # read header line
        header = None
        for row in rdr:
            if len(row) == 0:
                continue
            header = [c.strip().lower() for c in row]
            break

    if header is None:
        raise RuntimeError("Empty IMU file")

    def find_any(subs):
        for i, t in enumerate(header):
            for s in subs:
                if s in t:
                    return i
        return None

    idx_sec = find_any(['sec', 'time', 'timestamp'])
    idx_nsec = find_any(['nsec', 'nano'])
    idx_wx = find_any(['wx', 'gx', 'gyro_x', 'gyro'])
    idx_wy = find_any(['wy', 'gy', 'gyro_y'])
    idx_wz = find_any(['wz', 'gz', 'gyro_z'])
    idx_ax = find_any(['ax', 'acc_x', 'accel_x'])
    idx_ay = find_any(['ay', 'acc_y', 'accel_y'])
    idx_az = find_any(['az', 'acc_z', 'accel_z'])

    times = []
    gy = []
    ac = []

    with open(p, 'r') as f:
        rdr = csv.reader(f)
        next(rdr, None)  # skip header
        for row in rdr:
            if len(row) == 0:
                continue
            try:
                if idx_sec is not None:
                    s = float(row[idx_sec])
                    ns = float(row[idx_nsec]) if idx_nsec is not None else 0.0
                    t = s + ns * 1e-9
                else:
                    # fallback: first column assumed full timestamp (seconds)
                    t = float(row[0])

                wx = float(row[idx_wx]) * GYRO_SCALE
                wy = float(row[idx_wy]) * GYRO_SCALE
                wz = float(row[idx_wz]) * GYRO_SCALE

                ax = float(row[idx_ax]) * ACC_SCALE
                ay = float(row[idx_ay]) * ACC_SCALE
                az = float(row[idx_az]) * ACC_SCALE

                times.append(t)
                gy.append([wx, wy, wz])
                ac.append([ax, ay, az])
            except Exception:
                continue

    times = np.asarray(times, dtype=np.float64)
    gyro = np.asarray(gy, dtype=np.float64)
    accel = np.asarray(ac, dtype=np.float64)

    order = np.argsort(times)
    times = times[order]
    gyro = gyro[order]
    accel = accel[order]

    return times, gyro, accel


# ----------------- Integration driver (robust) -----------------
def integrate_imu(times, gyro, accel):
    if len(times) == 0:
        return np.array([]), np.array([]), np.array([])

    estimator = StateEstimator()

    # initialize orientation
    n_init = min(INIT_ORIENTATION_SAMPLES, len(accel))
    if n_init >= 5:
        estimator.initialize_orientation(accel[:n_init])

    out_t = []
    out_p = []
    out_q = []

    # buffers for adaptive ZUPT / bias estimation
    window_acc = []
    window_gyro = []
    stationary_counter = 0

    for i in range(len(times) - 1):
        t0 = times[i]
        t1 = times[i + 1]
        dt = t1 - t0
        if dt <= 0 or dt > MAX_DT:
            # skip or fallback small dt
            dt = DT_FALLBACK

        # feed filtered update
        p, v, q = estimator.update(dt, accel[i], gyro[i])

        # running windows
        window_acc.append(accel[i])
        window_gyro.append(gyro[i])
        if len(window_acc) > MIN_STATIONARY_COUNT:
            window_acc.pop(0)
        if len(window_gyro) > MIN_STATIONARY_COUNT:
            window_gyro.pop(0)

        # compute metrics for ZUPT
        acc_arr = np.asarray(window_acc)
        gyro_arr = np.asarray(window_gyro)
        acc_std = float(np.std(np.linalg.norm(acc_arr, axis=1))) if acc_arr.size else 999.0
        gyro_mag = float(np.linalg.norm(gyro[i]))

        is_stationary = (acc_std < ZUPT_ACC_STD_THRESH) and (gyro_mag < ZUPT_GYRO_THRESH)

        if is_stationary:
            stationary_counter += 1
        else:
            stationary_counter = 0

        # if stationary for several consecutive samples, apply ZUPT and estimate gyro bias
        if stationary_counter >= MIN_STATIONARY_COUNT:
            estimator.apply_zupt()
            # estimate gyro bias from window median
            bias_est = np.median(gyro_arr, axis=0)
            # slowly adapt bias
            estimator.gyro_bias = 0.98 * estimator.gyro_bias + 0.02 * bias_est

        out_t.append(t1)
        out_p.append(p)
        out_q.append(q)

    # add last sample state
    if len(out_t) == 0:
        out_t = np.array([times[-1]])
        out_p = np.array([estimator.p.copy()])
        out_q = np.array([estimator.q.as_quat().copy()])
    else:
        out_t = np.asarray(out_t)
        out_p = np.asarray(out_p)
        out_q = np.asarray(out_q)

    return out_t, out_p, out_q


# ----------------- Write G2O -----------------
def write_g2o(pos, quat, filename):
    # pos: (N,3), quat: (N,4) in [x,y,z,w]
    with open(filename, 'w') as f:
        # vertices
        for i, (p, q) in enumerate(zip(pos, quat)):
            qx, qy, qz, qw = q
            norm = np.linalg.norm(q)
            if norm == 0:
                qx, qy, qz, qw = 0, 0, 0, 1.0
            else:
                qx, qy, qz, qw = q / norm
            f.write(f"VERTEX_SE3:QUAT {i} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {qx:.6f} {qy:.6f} {qz:.6f} {qw:.6f}\n")

        # basic odometry edges with identity information matrix (tunable)
        # Format: EDGE_SE3:QUAT id1 id2 tx ty tz qx qy qz qw <information 21 vals>
        info_vals = "100 0 0 0 0 0 100 0 0 0 0 100 0 0 0 100 0 0 100 0 100"
        for i in range(len(pos) - 1):
            p1 = pos[i]; q1 = R.from_quat(quat[i])
            p2 = pos[i + 1]; q2 = R.from_quat(quat[i + 1])
            # relative transform in frame i
            t_rel = q1.inv().apply(p2 - p1)
            r_rel = (q1.inv() * q2).as_quat()  # x,y,z,w
            f.write(f"EDGE_SE3:QUAT {i} {i+1} {t_rel[0]:.6f} {t_rel[1]:.6f} {t_rel[2]:.6f} {r_rel[0]:.6f} {r_rel[1]:.6f} {r_rel[2]:.6f} {r_rel[3]:.6f} {info_vals}\n")


# ----------------- CLI -----------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--imu", default=DEFAULT_IMU)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--acc-scale", type=float, default=ACC_SCALE)
    ap.add_argument("--gyro-scale", type=float, default=GYRO_SCALE)
    args = ap.parse_args()

    ACC_SCALE = args.acc_scale
    GYRO_SCALE = args.gyro_scale

    t_imu, gyro, accel = read_imu_sec_nsec_csv(args.imu)

    if len(t_imu) == 0:
        print("No IMU samples loaded.")
        raise SystemExit(1)

    # Apply scales (in case they were not applied earlier)
    gyro *= GYRO_SCALE
    accel *= ACC_SCALE

    t_out, p_out, q_out = integrate_imu(t_imu, gyro, accel)

    if p_out.size == 0:
        print("Integration failed.")
        raise SystemExit(1)

    write_g2o(p_out, q_out, args.out)
    print(f"Written G2O with {len(p_out)} vertices -> {args.out}")
    print(f"Final position: {p_out[-1]}")
