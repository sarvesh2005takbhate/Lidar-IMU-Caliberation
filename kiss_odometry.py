import sys
import os
import glob
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation
import icp  

DEFAULT_SCAN_DIR = "/home/sarvesh/Mr_Project/ouster_Scan/ouster_scan"
OUTPUT_POSE_FILE = 'odometry_poses.txt'
VOXEL_SIZE = 0.5        # Downsample resolution (meters)
MAX_FRAMES = None       # Process all frames (set to int to limit)
ICP_MAX_ITER = 30       # ICP iterations per frame
ICP_TOLERANCE = 1e-6    # ICP convergence threshold
MAX_CORRESPONDENCE_DIST = 2.0  # Max point matching distance (meters)
NORMAL_RADIUS = 1.0     # Normal estimation radius (meters)


def find_pointcloud_files(scan_dir):
    patterns = ['*.ply', '*.pcd', '*.bin']
    files = []
    for p in patterns:
        files.extend(glob.glob(os.path.join(scan_dir, p)))
    
    files = sorted(files)
    
    if not files:
        print(f"No point clouds found in {scan_dir}")
        sys.exit(1)
    
    return files


def preprocess_cloud(file_path, voxel_size):
   
    try:
        if file_path.endswith('.bin'):
            pts = np.fromfile(file_path, dtype=np.float32).reshape(-1, 4)
            pts = pts[:, :3]  # Take only XYZ
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pts)
        else:
            pcd = o3d.io.read_point_cloud(file_path)
        
        if pcd.is_empty() or len(pcd.points) < 100:
            return None
        
        pcd_down = pcd.voxel_down_sample(voxel_size=voxel_size)
        
        pcd_down, _ = pcd_down.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        
        pts = np.asarray(pcd_down.points, dtype=np.float64)
        
        if len(pts) < 100:
            return None
        
        return pts
        
    except Exception as e:
        print(f" Error reading {file_path}: {e}")
        return None


def run_odometry_stream(files, max_frames=None):
    poses = [np.eye(4)]  # Initial pose T_world_0
    icp_errors = []      # Track alignment quality
    
    print(f"Starting LiDAR Odometry")
    print(f"Loading Frame 0: {os.path.basename(files[0])}")
    
    prev_cloud = preprocess_cloud(files[0], VOXEL_SIZE)
    if prev_cloud is None:
        print("First frame is empty or invalid.")
        return []
    
    print(f"✓ Frame 0 loaded: {len(prev_cloud)} points")
    
    num_frames = len(files) if max_frames is None else min(len(files), max_frames)
    
    for i in range(1, num_frames):
        file_path = files[i]
        print(f"\n--- Frame {i}/{num_frames-1} ---")
        print(f"File: {os.path.basename(file_path)}")
        
        # Load and preprocess current frame
        curr_cloud = preprocess_cloud(file_path, VOXEL_SIZE)
        if curr_cloud is None:
            print(" Skipped (empty or invalid cloud)")
            poses.append(poses[-1].copy())
            continue
        
        print(f"Points: {len(curr_cloud)}")
        
        try:
            T_prev_curr, aligned_cloud, error = icp.icp_point_to_plane(
                source_points=curr_cloud,
                target_points=prev_cloud,
                max_iterations=ICP_MAX_ITER,
                tolerance=ICP_TOLERANCE,
                max_correspondence_distance=MAX_CORRESPONDENCE_DIST,
                normal_radius=NORMAL_RADIUS
            )
            
            icp_errors.append(error)
            print(f"ICP Error: {error:.6f}m")
            
        except Exception as e:
            print(f"❌ ICP failed: {e}")
            T_prev_curr = np.eye(4)
            icp_errors.append(np.inf)
        
        # T_prev_curr transforms curr → prev coordinate frame
        # To get motion from prev → curr, we need the inverse
        T_curr_prev = np.linalg.inv(T_prev_curr)
        
        # Accumulate: T_world_curr = T_world_prev @ T_prev_curr
        T_world_prev = poses[-1]
        T_world_curr = T_world_prev @ T_curr_prev
        
        poses.append(T_world_curr)
        
        # Extract translation for logging
        translation = np.linalg.norm(T_curr_prev[:3, 3])
        print(f"Motion: {translation:.3f}m")
        
        # Update reference frame
        prev_cloud = curr_cloud
    
    print(f"✓ Odometry Complete: {len(poses)} poses")
    
    # Print statistics
    if icp_errors:
        valid_errors = [e for e in icp_errors if e != np.inf]
        if valid_errors:
            print(f"ICP Statistics:")
            print(f"  Mean Error: {np.mean(valid_errors):.6f}m")
            print(f"  Median Error: {np.median(valid_errors):.6f}m")
            print(f"  Max Error: {np.max(valid_errors):.6f}m")
    
    return poses


def save_poses_matrix_format(poses, output_file):
    
    print(f"\nSaving poses to {output_file}...")

    with open(output_file, 'w') as f:
        f.write("# timestamp r11 r12 r13 r21 r22 r23 r31 r32 r33 x y z\n")

        for i, pose in enumerate(poses):
            R = pose[:3, :3]
            t = pose[:3, 3]

            f.write(
                f"{i:06d} "
                f"{R[0,0]:.6f} {R[0,1]:.6f} {R[0,2]:.6f} "
                f"{R[1,0]:.6f} {R[1,1]:.6f} {R[1,2]:.6f} "
                f"{R[2,0]:.6f} {R[2,1]:.6f} {R[2,2]:.6f} "
                f"{t[0]:.6f} {t[1]:.6f} {t[2]:.6f}\n"
            )

    print(f"Saved {len(poses)} poses.")



def plot_trajectory(poses, title="LiDAR Odometry Trajectory"):
    traj = np.array([pose[:3, 3] for pose in poses])
    
    plt.figure(figsize=(12, 10))
    
    plt.plot(traj[:, 0], traj[:, 1], '-b', linewidth=2, 
             label='Odometry Trajectory', alpha=0.7)
    
    plt.scatter(traj[0, 0], traj[0, 1], c='green', s=200, 
               marker='o', label='Start', edgecolors='black', linewidths=2, zorder=5)
    plt.scatter(traj[-1, 0], traj[-1, 1], c='red', s=200, 
               marker='s', label='End', edgecolors='black', linewidths=2, zorder=5)
    
    step = max(1, len(traj) // 20)
    plt.scatter(traj[::step, 0], traj[::step, 1], c='gray', 
               s=30, alpha=0.5, zorder=3)
    
    total_distance = np.sum(np.linalg.norm(np.diff(traj, axis=0), axis=1))
    displacement = np.linalg.norm(traj[-1] - traj[0])
    
    plt.xlabel('X (meters)', fontsize=12)
    plt.ylabel('Y (meters)', fontsize=12)
    plt.title(f'{title}\n'
             f'Frames: {len(poses)} | Voxel: {VOXEL_SIZE}m | '
             f'Distance: {total_distance:.1f}m | Displacement: {displacement:.1f}m',
             fontsize=14, fontweight='bold')
    plt.axis('equal')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11, loc='best')
    plt.tight_layout()
    
    # Save figure
    output_fig = OUTPUT_POSE_FILE.replace('.txt', '_trajectory.png')
    plt.savefig(output_fig, dpi=300, bbox_inches='tight')
    print(f"Trajectory plot saved to {output_fig}")
    
    plt.show()


if __name__ == "__main__":
    input_dir = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SCAN_DIR
    
    # Find all point cloud files
    pcd_files = find_pointcloud_files(input_dir)
    print(f"\nFound {len(pcd_files)} point cloud files")
    print(f"Directory: {input_dir}")
    
    # Run odometry
    poses = run_odometry_stream(pcd_files, max_frames=MAX_FRAMES)
    
    if len(poses) > 1:
        # Save poses
        save_poses_matrix_format(poses, OUTPUT_POSE_FILE)
        
        # Visualize trajectory
        plot_trajectory(poses)
    else:
        print("Odometry failed: Not enough valid poses generated")