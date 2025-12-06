import numpy as np
import pandas as pd
import os
import glob
import re


imu_df = pd.read_csv("/home/sarvesh/Mr_Project/Lidar-IMU/IMU_dATA.csv")

imu_times = imu_df["sec"].astype(float).values + imu_df["nsec"].astype(float).values * 1e-9
imu_values = imu_df[[
    "wx [rad s^-1]", "wy [rad s^-1]", "wz [rad s^-1]",
    "ax [m s^-2]", "ay [m s^-2]", "az [m s^-2]"
]].astype(float).values

# Ensure sorted order
order = np.argsort(imu_times)
imu_times = imu_times[order]
imu_values = imu_values[order]

def get_lidar_time_from_filename(fname):
    nums = re.findall(r"\d+", fname)
    if len(nums) < 2:
        return None
    sec = float(nums[-2])
    nsec = float(nums[-1])
    return sec + nsec * 1e-9


lidar_dir = "/home/sarvesh/Mr_Project/ouster_Scan/ouster_scan"
lidar_files = sorted(glob.glob(os.path.join(lidar_dir, "cloud_*.pcd")))

lidar_times = []
for f in lidar_files:
    ts = get_lidar_time_from_filename(os.path.basename(f))
    if ts is not None:
        lidar_times.append(ts)

lidar_times = np.asarray(lidar_times, dtype=float)


# ------------------------------------------------------------
# 3. IMU linear interpolation function
# ------------------------------------------------------------
def interpolate_imu(time_array, value_array, target_t):
    idx = np.searchsorted(time_array, target_t)

    if idx == 0:
        return value_array[0]
    if idx >= len(time_array):
        return value_array[-1]

    t0, t1 = time_array[idx - 1], time_array[idx]
    v0, v1 = value_array[idx - 1], value_array[idx]

    ratio = (target_t - t0) / (t1 - t0 + 1e-12)
    return v0 + ratio * (v1 - v0)


synced = []

for t in lidar_times:
    imu_interp = interpolate_imu(imu_times, imu_values, t)
    synced.append([t, *imu_interp])


synced = np.array(synced)


out_file = "lidar_synced_imu.txt"
np.savetxt(
    out_file,
    synced,
    fmt="%.9f",
    header="lidar_timestamp wx wy wz ax ay az"
)

print(f"✓ Saved synchronized IMU data → {out_file}")
print(f"Total LiDAR frames: {len(lidar_times)}")
print(f"Total IMU samples: {len(imu_times)}")
