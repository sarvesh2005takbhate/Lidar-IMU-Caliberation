import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


def apply_transform(points, T):
    pts_h = np.hstack([points, np.ones((points.shape[0], 1))])
    return (T @ pts_h.T).T[:, :3]


def get_normals(points, radius=0.5, max_nn=30):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=max_nn)
    )
    
    pcd.orient_normals_consistent_tangent_plane(k=max_nn)
    
    return np.asarray(pcd.normals)


def solve_point_to_plane(source_points, target_points, target_normals):
    # Construct the A matrix and b vector
    # A = [p_s × n_t, n_t]  (Nx6 matrix)
    # b = (p_t - p_s) · n_t  (Nx1 vector)
    
    cross_p_n = np.cross(source_points, target_normals)
    
    A = np.hstack((cross_p_n, target_normals))
    
    diff_vec = target_points - source_points
    b = np.sum(diff_vec * target_normals, axis=1)
    

    x, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)
    
    alpha, beta, gamma = x[0], x[1], x[2]
    tx, ty, tz = x[3], x[4], x[5]
    
    skew_symmetric = np.array([
        [0, -gamma, beta],
        [gamma, 0, -alpha],
        [-beta, alpha, 0]
    ])
    R = np.eye(3) + skew_symmetric
    
    U, _, Vt = np.linalg.svd(R)
    R = U @ Vt
    
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = U @ Vt
    
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [tx, ty, tz]
    
    return T


def icp_point_to_plane(source_points, target_points, max_iterations=50, 
                       tolerance=1e-6, max_correspondence_distance=1.0,
                       normal_radius=0.5):
    
    if source_points.shape[0] < 3 or target_points.shape[0] < 3:
        raise ValueError("Point clouds must have at least 3 points")
    
    src = np.copy(source_points)
    T_total = np.eye(4)
    prev_error = float('inf')
    
    print("Computing target normals...")
    target_normals_all = get_normals(target_points, radius=normal_radius)
    
    tree = cKDTree(target_points)
    
    for i in range(max_iterations):
        distances, indices = tree.query(src, workers=-1)
        
        valid_mask = distances < max_correspondence_distance
        
        src_valid = src[valid_mask]
        matched_target_points = target_points[indices[valid_mask]]
        matched_target_normals = target_normals_all[indices[valid_mask]]
        
        T_step = solve_point_to_plane(src_valid, matched_target_points, 
                                     matched_target_normals)
        
        src = apply_transform(src, T_step)
        T_total = T_step @ T_total
        
  
        src_valid_updated = src[valid_mask]
        plane_errors = np.abs(
            np.sum((matched_target_points - src_valid_updated) * matched_target_normals, axis=1)
        )
        mean_error = np.mean(plane_errors)
        
        if i % 10 == 0 or i == max_iterations - 1:
            print(f"Iteration {i}: Mean Error = {mean_error:.6f}, "
                  f"Valid Correspondences = {np.sum(valid_mask)}")
        
        # Check convergence
        if abs(prev_error - mean_error) < tolerance:
            print(f"Converged at iteration {i}")
            break
        
        prev_error = mean_error
    
    return T_total, src, prev_error