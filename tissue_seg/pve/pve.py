import os
import sys
import argparse
import subprocess
import numpy as np
import nibabel as nib
import nibabel.affines as nib_affines
import pandas as pd
from cvxopt import matrix, solvers
import scipy.sparse as sp

# 屏蔽 CVXOPT 输出，保持集群日志整洁
solvers.options['show_progress'] = False
os.environ["PYTHONIOENCODING"] = "utf-8"

# ==========================================
# 1. 核心算法函数：权重生成与 QP 优化
# ==========================================

def get_analytical_weights_47ch(lmbda=0.7):
    """
    基于球谐函数信号能量衰减理论计算 47 通道权重。
    公式：W(L) = exp(-lambda * L) / Num_Channels_in_L
    通道结构: [45个 WM (SH Order 8), 1个 GM, 1个 CSF]
    """
    w = np.zeros(47)
    # L=0 项包含: WM_L0 (idx 0), GM (idx 45), CSF (idx 46)
    layers = [
        (0, 1, 0, 'WM_L0'),
        (1, 6, 2, 'WM_L2'),
        (6, 15, 4, 'WM_L4'),
        (15, 28, 6, 'WM_L6'),
        (28, 45, 8, 'WM_L8'),
        (45, 46, 0, 'GM'),
        (46, 47, 0, 'CSF')
    ]
    for start, end, L, name in layers:
        num_ch = end - start
        energy_l = np.exp(-lmbda * L)
        w[start:end] = energy_l / num_ch
    return w / np.sum(w)

def generate_pve_gt(high_res_path, low_res_path, num_classes=4, M=7):
    """ 下采样高分辨率标签生成 Ground Truth PVE """
    img_hi = nib.load(high_res_path)
    img_lo = nib.load(low_res_path)
    data_hi = np.squeeze(img_hi.get_fdata()).astype(np.int16)
    aff_hi, aff_lo = img_hi.affine, img_lo.affine
    T_lo_to_hi = np.linalg.inv(aff_hi) @ aff_lo

    offsets = np.linspace(-0.5 + 1/(2*M), 0.5 - 1/(2*M), M)
    ox, oy, oz = np.meshgrid(offsets, offsets, offsets, indexing='ij')
    mapped_offsets = np.vstack([ox.ravel(), oy.ravel(), oz.ravel()]).T @ T_lo_to_hi[:3, :3].T

    gt_pve = np.zeros((*img_lo.shape[:3], num_classes), dtype=np.float32)
    for i in range(img_lo.shape[0]):
        j_idx, k_idx = np.meshgrid(np.arange(img_lo.shape[1]), np.arange(img_lo.shape[2]), indexing='ij')
        base_coords = np.vstack([np.full_like(j_idx, i).ravel(), j_idx.ravel(), k_idx.ravel()]).T
        mapped_base = nib_affines.apply_affine(T_lo_to_hi, base_coords)
        hi_idx = np.round(mapped_base[:, None, :] + mapped_offsets[None, :, :]).astype(np.int32)
        for axis in range(3):
            hi_idx[..., axis] = np.clip(hi_idx[..., axis], 0, data_hi.shape[axis]-1)
        sampled = data_hi[hi_idx[..., 0], hi_idx[..., 1], hi_idx[..., 2]].reshape(img_lo.shape[1], img_lo.shape[2], M**3)
        for c in range(num_classes):
            gt_pve[i, :, :, c] = np.sum(sampled == c, axis=-1) / (M**3)
    return gt_pve

def compute_weights_qp(target_f, neighbor_fs):
    n = neighbor_fs.shape[0]
    P = matrix(2.0 * np.dot(neighbor_fs, neighbor_fs.T).astype(np.double))
    q = matrix(-2.0 * np.dot(target_f, neighbor_fs.T).astype(np.double))
    G, h = matrix(-np.eye(n).astype(np.double)), matrix(np.zeros(n).astype(np.double))
    A, b = matrix(np.ones((1, n)).astype(np.double)), matrix(1.0)
    try:
        sol = solvers.qp(P, q, G, h, A, b)
        return np.array(sol['x']).flatten()
    except:
        return np.ones(n) / n

def run_pve_optimization(init_pve, feature_map, atol=0.05, max_iter=20):
    X, Y, Z, K = init_pve.shape
    max_vals = np.max(init_pve, axis=-1)
    boundary_mask = np.logical_and(max_vals < (1.0 - atol), init_pve[..., 0] < 0.95)
    boundary_coords = [tuple(c) for c in np.argwhere(boundary_mask)]

    if not boundary_coords: return init_pve, boundary_mask

    row, col, data = [], [], []
    for i, coord in enumerate(boundary_coords):
        x, y, z = coord

        ## 26 neighbor
        #neighbors = [(nx, ny, nz) for nx in range(x-1, x+2) for ny in range(y-1, y+2) for nz in range(z-1, z+2)
        #             if (nx, ny, nz) != coord and 0 <= nx < X and 0 <= ny < Y and 0 <= nz < Z]

        ## 18 neighbor
        #neighbors = [(nx, ny, nz) for nx in range(x-1, x+2) for ny in range(y-1, y+2) for nz in range(z-1, z+2)
        #             if (nx, ny, nz) != coord and 0 <=nx < X and 0 <= ny < Y and 0 <=nz < Z and abs(nx-x) + abs(ny-y) + abs(nz-z) <= 2]
        ## 6 neighbor
        neighbors = [(nx, ny, nz) for nx in range(x-1, x+2) for ny in range(y-1, y+2) for nz in range(z-1, z+2)
                     if (nx, ny, nz) != coord and 0 <=nx < X and 0 <= ny < Y and 0 <=nz < Z and abs(nx-x) + abs(ny-y) + abs(nz-z) <= 1]
        w = compute_weights_qp(feature_map[coord], np.array([feature_map[idx] for idx in neighbors]))
        for ni, wi in zip(neighbors, w):
            row.append(i); col.append(np.ravel_multi_index(ni, (X, Y, Z))); data.append(wi)

    W = sp.csr_matrix((data, (row, col)), shape=(len(boundary_coords), X*Y*Z))
    bx, by, bz = tuple(np.array(boundary_coords).T)
    curr_pve = init_pve.copy()
    for _ in range(max_iter):
        new_ratios = W.dot(curr_pve.reshape(-1, K))
        new_ratios = np.clip(new_ratios, 0, 1)
        curr_pve[bx, by, bz] = new_ratios / (np.sum(new_ratios, axis=-1, keepdims=True) + 1e-8)
    return curr_pve, boundary_mask

# ==========================================
# 2. 单被试处理单元 (支持 Slicer Docker 与 47通道加权)
# ==========================================

def run_split_merge_pipeline(predict_nii, final_output_prefix, slicer_worker=None, slicer_exe=None):
    """
    使用 Slicer Docker 容器执行 4D 拆分与 PVE 初始化
    """
    predict_nii = os.path.abspath(predict_nii)
    work_dir = os.path.dirname(predict_nii)
    predict_file_name = os.path.basename(predict_nii)
    base_output_name = os.path.basename(final_output_prefix)

    slicer_script_host = os.path.abspath(
        slicer_worker or os.environ.get("PVE_SLICER_WORKER") or
        os.path.join(os.path.dirname(__file__), "slicer_worker.py")
    )
    if not os.path.isfile(slicer_script_host):
        raise FileNotFoundError(f"Slicer worker missing: {slicer_script_host}")
    slicer_script_container = "/worker.py"
    abs_host_dir = os.path.abspath(work_dir)

    docker_cmd = [
        "docker", "run", "--rm", "--network", "none",
        "-v", f"{abs_host_dir}:{abs_host_dir}",
        "-v", f"{slicer_script_host}:{slicer_script_container}:ro",
        "slicer/slicer-notebook:latest",
        "/home/sliceruser/Slicer-4.11.0-2020-05-11-linux-amd64/Slicer", "--no-main-window", "--no-splash",
        "--python-script", slicer_script_container,
        f"{abs_host_dir}/{predict_file_name}",
        f"{abs_host_dir}/{base_output_name}"
    ]

    if slicer_exe:
        slicer_cmd = [
            os.fspath(slicer_exe), "--no-main-window", "--python-script",
            slicer_script_host, predict_nii, os.path.abspath(final_output_prefix),
        ]
    else:
        slicer_cmd = docker_cmd

    print(f"[Slicer] Processing: {predict_file_name}")
    try:
        subprocess.run(slicer_cmd, check=True)
        aligned_3d_files = []
        for c in range(4):
            src = os.path.join(work_dir, f"{base_output_name}_class_{c}.nii.gz")
            dst = os.path.join(work_dir, f"{base_output_name}_class_{c}_aligned.nii.gz")
            subprocess.run(["mrconvert", src, dst, "-stride", predict_nii, "-force", "-quiet"], check=True)
            aligned_3d_files.append(dst)

        tmp_final_nii = f"{final_output_prefix}_tmp.nii.gz"
        subprocess.run(["mrcat"] + aligned_3d_files + [tmp_final_nii, "-axis", "3", "-force", "-quiet"], check=True)

        img = nib.load(tmp_final_nii)
        np.save(f"{final_output_prefix}.npy", img.get_fdata())
        os.rename(tmp_final_nii, f"{final_output_prefix}.nii.gz")

        for f in aligned_3d_files:
            if os.path.exists(f): os.remove(f)
    except Exception as e:
        print(f"[ERROR] Slicer initialization failed: {e}")
        raise e

def process_subject(sub_id, features, data_root, output_dir):
    sub_dir = os.path.join(data_root, sub_id)
    predict_nii = os.path.join(sub_dir, "dwi/predict.nii.gz")
    label_nii   = os.path.join(sub_dir, "dwi/label.nii.gz")
    init_npy    = os.path.join(sub_dir, "dwi/pve_init.npy")
    if (os.path.exists(os.path.join(output_dir, f"res_{sub_id}.csv"))):
        return

    analytical_weights = get_analytical_weights_47ch(lmbda=0.7)
    results = []

    try:
        if not os.path.exists(init_npy):
            run_split_merge_pipeline(predict_nii, f"{sub_dir}/dwi/pve_init")

        init_pve = np.load(init_npy)
        gt_pve = generate_pve_gt(label_nii, predict_nii)
        eval_mask = np.logical_and(np.max(gt_pve, axis=-1) < 0.95, gt_pve[..., 0] < 0.95)
        m_l2_init = np.mean(np.linalg.norm(init_pve - gt_pve, ord=2, axis=-1)[eval_mask])

        for feature_name in features:
            try:
                feature_nii = os.path.join(sub_dir, f"dwi/{feature_name}.nii.gz")
                feature_map = nib.load(feature_nii).get_fdata()
                if feature_map.ndim == 3: feature_map = feature_map[..., np.newaxis]

                # --- 47通道特化加权 (保留强度梯度) ---
                if feature_map.shape[-1] == 47:
                    feature_map = feature_map * analytical_weights

                final_pve, _ = run_pve_optimization(init_pve, feature_map)
                m_l2_final = np.mean(np.linalg.norm(final_pve - gt_pve, ord=2, axis=-1)[eval_mask])

                results.append({
                    "Subject": sub_id, "Feature": feature_name,
                    "L2_Init": round(m_l2_init, 6), "L2_Final": round(m_l2_final, 6),
                    "Improvement_%": round((m_l2_init - m_l2_final) / m_l2_init * 100, 2),
                    "Status": "OK"
                })
            except Exception as e_feat:
                results.append({"Subject": sub_id, "Feature": feature_name, "Status": f"Err: {str(e_feat)}"})

    except Exception as e_sub:
        for f_name in features: results.append({"Subject": sub_id, "Feature": f_name, "Status": f"Global Err: {str(e_sub)}"})

    pd.DataFrame(results).to_csv(os.path.join(output_dir, f"res_{sub_id}.csv"), index=False)
    print(f"[COMPLETE] {sub_id}")

# ==========================================
# 3. Slurm 调度入口
# ==========================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Slurm Array PVE Worker")
    parser.add_argument("--task_id", type=int, help="Slurm Array Task ID")
    parser.add_argument("--merge", action="store_true", help="Merge results")
    args = parser.parse_args()

    root_dir = "/home/liukai/data/hcp_prep/orig"
    nnunet_dir = os.path.join(root_dir, "nnunet_inference_output")
    output_dir = "slurm_results_26neighbors"
    os.makedirs(output_dir, exist_ok=True)

    subjects = sorted(list(set([f.split('.')[0] for f in os.listdir(nnunet_dir) if f.endswith('.nii.gz')])))
    features = ["data","dt","odf_merge",] # 这里的 odf 即为 47通道数据

    if args.task_id is not None:
        if 0 <= args.task_id < len(subjects):
            process_subject(subjects[args.task_id], features, root_dir, output_dir)
    elif args.merge:
        all_csvs = [os.path.join(output_dir, f) for f in os.listdir(output_dir) if f.endswith('.csv')]
        if all_csvs:
            final_df = pd.concat([pd.read_csv(f) for f in all_csvs], ignore_index=True)
            final_df.sort_values(by=["Subject", "Feature"], inplace=True)
            final_df.to_csv("final_pve_analytical_results_26neighbor.csv", index=False)
    else:
        print(f"Total: {len(subjects)} subjects. Slurm Array: 0-{len(subjects)-1}")
