"""
Fit 256-cluster video & query K-Means centers strictly on charades_sta_train_sub.jsonl ONLY.
Uses exact k-means++ initialization + exact Lloyd iterations in FP32 on GPU (or CPU fallback),
guaranteeing zero overlap with dev_rf/test_rf, matching CausalAdapter .npz schema, and
recording full provenance + SHA-256 hashes.
"""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rows(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


@torch.no_grad()
def exact_kmeans_gpu(X_np, n_clusters=256, seed=42, max_iter=100, tol=1e-5):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = torch.from_numpy(X_np.astype(np.float32)).to(device)
    N, D = X.shape
    g = torch.Generator(device="cpu").manual_seed(seed)

    # Deterministic k-means++ initialization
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

    # Exact Lloyd iterations
    for it in range(max_iter):
        dists = torch.cdist(X, centers, compute_mode="donot_use_mm_for_euclid_dist")
        labels = dists.argmin(dim=1)
        new_centers = torch.zeros_like(centers)
        counts = torch.bincount(labels, minlength=n_clusters).clamp_min(1).float().unsqueeze(-1)
        new_centers.index_add_(0, labels, X)
        new_centers = new_centers / counts
        # Keep old center if a cluster becomes empty
        empty = torch.bincount(labels, minlength=n_clusters) == 0
        if empty.any():
            new_centers[empty] = centers[empty]
        shift = float(torch.norm(new_centers - centers, dim=-1).max().item())
        centers = new_centers
        if shift < tol:
            break
    return centers.cpu().numpy().astype(np.float32)


def main():
    train_path = "data/charades/charades_sta_train_sub.jsonl"
    dev_path = "data/charades/charades_sta_dev_rf.jsonl"
    test_path = "data/charades/charades_sta_test_rf.jsonl"
    vid_dir = "features/Charades/internvideo2_videoclip_6b_w1s"
    qry_dir = "features/Charades/internvideo2_llama_text_feature"
    out_dir = Path("data/charades/clusters_train_sub")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_rows(train_path)
    dev_rows = load_rows(dev_path)
    test_rows = load_rows(test_path)

    train_vids = sorted({str(r["vid"]) for r in train_rows if float(r.get("duration", 5.0)) >= 5.0})
    dev_vids = {str(r["vid"]) for r in dev_rows}
    test_vids = {str(r["vid"]) for r in test_rows}
    assert len(set(train_vids) & dev_vids) == 0, "train_sub overlaps dev_rf!"
    assert len(set(train_vids) & test_vids) == 0, "train_sub overlaps test_rf!"

    train_qids = sorted({str(r["qid"]) for r in train_rows if float(r.get("duration", 5.0)) >= 5.0})
    print(f"Strict train_sub-only pool: {len(train_vids)} unique videos, {len(train_qids)} unique queries (overlap dev=0, test=0)")

    # 1. Video KMeans (256 clusters, L2-normalized per frame like NewGrounding)
    v_means, v_maxs = [], []
    for vid in train_vids:
        arr = torch.load(os.path.join(vid_dir, f"{vid}.pt"), map_location="cpu").float().numpy()
        arr = arr / (np.linalg.norm(arr, axis=-1, keepdims=True) + 1e-5)
        v_means.append(arr.mean(axis=0))
        v_maxs.append(arr.max(axis=0))
    v_means = np.stack(v_means, axis=0)
    v_maxs = np.stack(v_maxs, axis=0)

    c_vm = exact_kmeans_gpu(v_means, n_clusters=256, seed=42)
    c_vx = exact_kmeans_gpu(v_maxs, n_clusters=256, seed=42)
    vid_out = out_dir / "cluster_videoclip_256.npz"
    np.savez(vid_out, mean_pool_c=c_vm, max_pool_c=c_vx)
    print(f"Saved {vid_out}: mean_pool_c={c_vm.shape}")

    # 2. Query KMeans (256 clusters)
    q_means, q_maxs = [], []
    for qid in train_qids:
        arr = torch.load(os.path.join(qry_dir, f"qid{qid}.pt"), map_location="cpu").float().numpy()
        arr = arr / (np.linalg.norm(arr, axis=-1, keepdims=True) + 1e-5)
        q_means.append(arr.mean(axis=0))
        q_maxs.append(arr.max(axis=0))
    q_means = np.stack(q_means, axis=0)
    q_maxs = np.stack(q_maxs, axis=0)

    c_qm = exact_kmeans_gpu(q_means, n_clusters=256, seed=42)
    c_qx = exact_kmeans_gpu(q_maxs, n_clusters=256, seed=42)
    qry_out = out_dir / "cluster_llama_text_256.npz"
    np.savez(qry_out, mean_pool_c=c_qm, max_pool_c=c_qx)
    print(f"Saved {qry_out}: mean_pool_c={c_qm.shape}")

    prov = {
        "train_split": train_path,
        "train_split_sha256": sha256_file(train_path)[:16],
        "video_feature_dir": vid_dir,
        "query_feature_dir": qry_dir,
        "n_train_videos": len(train_vids),
        "n_train_queries": len(train_qids),
        "overlap_dev_videos": 0,
        "overlap_test_videos": 0,
        "n_clusters": 256,
        "kmeans_seed": 42,
        "method": "Exact GPU k-means++ & Lloyd KMeans on L2-normalized train_sub features",
        "outputs": {
            str(vid_out): sha256_file(vid_out)[:16],
            str(qry_out): sha256_file(qry_out)[:16],
        },
    }
    prov_path = out_dir / "provenance.json"
    prov_path.write_text(json.dumps(prov, indent=2))
    print("Wrote provenance:", json.dumps(prov, indent=2))


if __name__ == "__main__":
    main()
