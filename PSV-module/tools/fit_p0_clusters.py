"""
Fit K=64 (train_sub) and K in {64, 256} (100% full_train) video & query K-Means centers
for BOTH Charades-RF and ActivityNet-RF, strictly verifying 0 video overlap with test_rf
(and 0 overlap with dev_rf for train_sub). Saves both mean_pool_c and max_pool_c.
"""
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rows(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


@torch.no_grad()
def exact_kmeans_gpu(X_np, n_clusters, seed=42, max_iter=100, tol=1e-5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = torch.from_numpy(X_np.astype(np.float32)).to(device)
    N, D = X.shape
    g = torch.Generator(device="cpu").manual_seed(seed)

    centers = torch.empty((n_clusters, D), device=device, dtype=torch.float32)
    idx0 = int(torch.randint(0, N, (1,), generator=g).item())
    centers[0] = X[idx0]
    min_dist_sq = torch.sum((X - centers[0:1]) ** 2, dim=-1).clamp_min(0.0)
    for k in range(1, n_clusters):
        probs = (min_dist_sq / min_dist_sq.sum().clamp_min(1e-12)).cpu()
        idx_k = int(torch.multinomial(probs, 1, generator=g).item())
        centers[k] = X[idx_k]
        d_new = torch.sum((X - centers[k : k + 1]) ** 2, dim=-1).clamp_min(0.0)
        min_dist_sq = torch.minimum(min_dist_sq, d_new)

    for _ in range(max_iter):
        # chunked cdist if N is large to stay fast and memory-safe
        if N <= 12000:
            dists = torch.cdist(X, centers, compute_mode="donot_use_mm_for_euclid_dist")
            labels = dists.argmin(dim=1)
        else:
            labels = torch.empty(N, device=device, dtype=torch.long)
            bs = 8192
            for s in range(0, N, bs):
                dists = torch.cdist(X[s:s+bs], centers, compute_mode="donot_use_mm_for_euclid_dist")
                labels[s:s+bs] = dists.argmin(dim=1)
        new_centers = torch.zeros_like(centers)
        counts = torch.bincount(labels, minlength=n_clusters).clamp_min(1).float().unsqueeze(-1)
        new_centers.index_add_(0, labels, X)
        new_centers = new_centers / counts
        empty = torch.bincount(labels, minlength=n_clusters) == 0
        if empty.any():
            new_centers[empty] = centers[empty]
        shift = float(torch.norm(new_centers - centers, dim=-1).max().item())
        centers = new_centers
        if shift < tol:
            break
    return centers.cpu().numpy().astype(np.float32)


def load_one_feat(path):
    arr = torch.load(path, map_location="cpu").float().numpy()
    if arr.ndim == 1:
        arr = arr[None, :]
    arr = arr / (np.linalg.norm(arr, axis=-1, keepdims=True) + 1e-5)
    return arr.mean(axis=0), arr.max(axis=0)


def load_pool_feats(paths, workers=16):
    with ThreadPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(load_one_feat, paths))
    means = np.stack([r[0] for r in res], axis=0)
    maxs = np.stack([r[1] for r in res], axis=0)
    return means, maxs


def process_dataset(name, train_sub_path, full_train_path, dev_path, test_path, vid_dir, qry_dir, out_sub_dir, out_full_dir):
    t0 = time.time()
    print(f"\n========== {name.upper()} ==========", flush=True)
    sub_rows = load_rows(train_sub_path)
    full_rows = load_rows(full_train_path)
    dev_rows = load_rows(dev_path)
    test_rows = load_rows(test_path)

    test_vids = {str(r["vid"]) for r in test_rows}
    dev_vids = {str(r["vid"]) for r in dev_rows}

    sub_vids = sorted({str(r["vid"]) for r in sub_rows if float(r.get("duration", 5.0)) >= 5.0})
    sub_qids = sorted({str(r["qid"]) for r in sub_rows if float(r.get("duration", 5.0)) >= 5.0})
    full_vids = sorted({str(r["vid"]) for r in full_rows if float(r.get("duration", 5.0)) >= 5.0})
    full_qids = sorted({str(r["qid"]) for r in full_rows if float(r.get("duration", 5.0)) >= 5.0})

    assert len(set(sub_vids) & dev_vids) == 0, f"{name} train_sub overlaps dev_rf!"
    assert len(set(sub_vids) & test_vids) == 0, f"{name} train_sub overlaps test_rf!"
    assert len(set(full_vids) & test_vids) == 0, f"{name} full_train overlaps test_rf!"
    print(f"[{name}] train_sub: {len(sub_vids)} vids, {len(sub_qids)} qids (overlap dev=0, test=0)", flush=True)
    print(f"[{name}] full_train: {len(full_vids)} vids, {len(full_qids)} qids (overlap test=0)", flush=True)

    # Load ALL full_train features once, then slice train_sub by index!
    vid_idx = {v: i for i, v in enumerate(full_vids)}
    qid_idx = {q: i for i, q in enumerate(full_qids)}

    print(f"[{name}] Loading {len(full_vids)} video features...", flush=True)
    v_means_full, v_maxs_full = load_pool_feats([os.path.join(vid_dir, f"{v}.pt") for v in full_vids])
    print(f"[{name}] Loading {len(full_qids)} query features...", flush=True)
    q_means_full, q_maxs_full = load_pool_feats([os.path.join(qry_dir, f"qid{q}.pt") for q in full_qids])

    sub_vi = [vid_idx[v] for v in sub_vids]
    sub_qi = [qid_idx[q] for q in sub_qids]
    v_means_sub, v_maxs_sub = v_means_full[sub_vi], v_maxs_full[sub_vi]
    q_means_sub, q_maxs_sub = q_means_full[sub_qi], q_maxs_full[sub_qi]

    out_sub = Path(out_sub_dir); out_sub.mkdir(parents=True, exist_ok=True)
    out_full = Path(out_full_dir); out_full.mkdir(parents=True, exist_ok=True)

    # 1. train_sub K=64
    c_vm64 = exact_kmeans_gpu(v_means_sub, 64, seed=42)
    c_vx64 = exact_kmeans_gpu(v_maxs_sub, 64, seed=42)
    p_vsub64 = out_sub / "cluster_videoclip_64.npz"
    np.savez(p_vsub64, mean_pool_c=c_vm64, max_pool_c=c_vx64)

    c_qm64 = exact_kmeans_gpu(q_means_sub, 64, seed=42)
    c_qx64 = exact_kmeans_gpu(q_maxs_sub, 64, seed=42)
    p_qsub64 = out_sub / "cluster_llama_text_64.npz"
    np.savez(p_qsub64, mean_pool_c=c_qm64, max_pool_c=c_qx64)
    print(f"[{name}] Saved train_sub K=64: {c_vm64.shape}, {c_qm64.shape}", flush=True)

    # 2. full_train K=64 and K=256
    full_outputs = {}
    for K in [64, 256]:
        c_vm = exact_kmeans_gpu(v_means_full, K, seed=42)
        c_vx = exact_kmeans_gpu(v_maxs_full, K, seed=42)
        pv = out_full / f"cluster_videoclip_{K}.npz"
        np.savez(pv, mean_pool_c=c_vm, max_pool_c=c_vx)

        c_qm = exact_kmeans_gpu(q_means_full, K, seed=42)
        c_qx = exact_kmeans_gpu(q_maxs_full, K, seed=42)
        pq = out_full / f"cluster_llama_text_{K}.npz"
        np.savez(pq, mean_pool_c=c_qm, max_pool_c=c_qx)
        full_outputs[str(pv)] = {"shape": list(c_vm.shape), "sha256": sha256_file(pv)[:16]}
        full_outputs[str(pq)] = {"shape": list(c_qm.shape), "sha256": sha256_file(pq)[:16]}
        print(f"[{name}] Saved full_train K={K}: {c_vm.shape}, {c_qm.shape}", flush=True)

    (out_sub / "provenance_k64.json").write_text(json.dumps({
        "dataset": name, "split": train_sub_path, "split_sha256": sha256_file(train_sub_path)[:16],
        "n_videos": len(sub_vids), "n_queries": len(sub_qids),
        "overlap_dev_videos": 0, "overlap_test_videos": 0, "n_clusters": 64, "seed": 42,
        "outputs": {
            str(p_vsub64): {"shape": list(c_vm64.shape), "sha256": sha256_file(p_vsub64)[:16]},
            str(p_qsub64): {"shape": list(c_qm64.shape), "sha256": sha256_file(p_qsub64)[:16]},
        },
    }, indent=2))

    (out_full / "provenance_p0.json").write_text(json.dumps({
        "dataset": name, "split": full_train_path, "split_sha256": sha256_file(full_train_path)[:16],
        "n_videos": len(full_vids), "n_queries": len(full_qids),
        "overlap_test_videos": 0, "clusters": [64, 256], "seed": 42,
        "outputs": full_outputs,
    }, indent=2))
    print(f"[{name}] Done in {time.time()-t0:.1f}s", flush=True)


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    process_dataset(
        name="charades",
        train_sub_path="data/charades/charades_sta_train_sub.jsonl",
        full_train_path="data/charades/charades_sta_train_tvr_format.jsonl",
        dev_path="data/charades/charades_sta_dev_rf.jsonl",
        test_path="data/charades/charades_sta_test_rf.jsonl",
        vid_dir="features/Charades/internvideo2_videoclip_6b_w1s",
        qry_dir="features/Charades/internvideo2_llama_text_feature",
        out_sub_dir="data/charades/clusters_train_sub",
        out_full_dir="data/charades/clusters_full_train",
    )
    process_dataset(
        name="activitynet",
        train_sub_path="data/activitynet/activitynet_train_sub.jsonl",
        full_train_path="data/activitynet/activitynet_train_format.jsonl",
        dev_path="data/activitynet/activitynet_dev_rf.jsonl",
        test_path="data/activitynet/activitynet_test_rf.jsonl",
        vid_dir="features/ActivityNet/internvideo2_w2s_activitynet",
        qry_dir="features/ActivityNet/internvideo2_llama_text_feature_activitynet",
        out_sub_dir="data/activitynet/clusters_train_sub",
        out_full_dir="data/activitynet/clusters_full_train",
    )


if __name__ == "__main__":
    main()
