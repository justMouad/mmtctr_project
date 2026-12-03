"""
MM-CTR Challenge - Task 1 (Multimodal Item Embedding)
Builds new 128-d item embeddings from the PROVIDED multimodal data only:
  - txt_emb_BERT (768-d)      from item_raw_feature.parquet
  - img_emb_CLIPRN50 (1024-d) from item_raw_feature.parquet
  - item_tags                 from item_info.parquet
  - user history (train.parquet item_seq) to learn which items co-occur

Two methods:
  --method pca          : standardise + concat BERT/CLIP -> PCA to 128 (fast baseline, CPU, ~1 min)
  --method contrastive  : small item tower trained with InfoNCE on consecutive items of user histories
                          (collaborative signal injected into content embeddings). Works on CPU.

The embedding model is trained SEPARATELY from the downstream CTR model (no end-to-end training),
which is what the rules require. Only train.parquet is used for training (no valid/test labels).

Output: <out>/item_info.parquet  (same schema as the original: item_id, item_tags, item_emb_d128,
        row 0 = padding row of zeros, kept exactly as the README requires).

Examples:
  python task1_embeddings.py --data MicroLens_1M_x2 --method pca --out MicroLens_1M_x2_pca
  python task1_embeddings.py --data MicroLens_1M_x2 --method contrastive --out MicroLens_1M_x2_con
Add --make_dataset to also copy train/valid/test parquet files into <out>, so <out> is a complete
drop-in replacement of the dataset folder.
"""
import argparse, os, shutil, time
import numpy as np
import polars as pl
from data_utils import read_split


def col_to_2d(series, dtype):
    arr = series.to_numpy()
    if arr.ndim != 2:
        arr = np.stack(list(arr))
    return arr.astype(dtype)


def load_features(data_dir):
    info = pl.read_parquet(os.path.join(data_dir, "item_info.parquet"))
    raw = pl.read_parquet(os.path.join(data_dir, "item_raw_feature.parquet"))
    n_items = int(info["item_id"].max()) + 1
    ids = raw["item_id"].to_numpy().astype(np.int64)
    txt = np.zeros((n_items, 768), np.float32)
    img = np.zeros((n_items, 1024), np.float32)
    txt[ids] = col_to_2d(raw["txt_emb_BERT"], np.float32)
    img[ids] = col_to_2d(raw["img_emb_CLIPRN50"], np.float32)
    tags = np.zeros((n_items, 5), np.int64)
    tags[info["item_id"].to_numpy().astype(np.int64)] = col_to_2d(info["item_tags"], np.int64)
    valid = np.zeros(n_items, bool)
    valid[ids] = True                      # row 0 (padding) stays invalid
    return info, txt, img, tags, valid, n_items


def standardise(x, valid):
    """z-score each column using real items only, then scale so the block has unit total variance."""
    mu = x[valid].mean(0, keepdims=True)
    sd = x[valid].std(0, keepdims=True) + 1e-6
    z = (x - mu) / sd
    z[~valid] = 0
    return z / np.sqrt(x.shape[1])


def finalise(E, valid):
    """z-score every dimension over real items; zero the padding row."""
    mu = E[valid].mean(0, keepdims=True)
    sd = E[valid].std(0, keepdims=True) + 1e-6
    E = (E - mu) / sd
    E[~valid] = 0.0
    return E.astype(np.float32)


# ----------------------------------------------------------------------------- PCA
def method_pca(txt, img, valid, dim, w_img):
    from sklearn.decomposition import PCA
    X = np.concatenate([standardise(txt, valid), w_img * standardise(img, valid)], 1)
    pca = PCA(n_components=dim, random_state=0)
    pca.fit(X[valid])
    print("PCA explained variance:", round(float(pca.explained_variance_ratio_.sum()), 4))
    E = pca.transform(X).astype(np.float32)
    return finalise(E, valid)


# ------------------------------------------------------------------ contrastive tower
def sample_pairs(seq_path, n_pairs, seed):
    rng = np.random.default_rng(seed)
    d = read_split(seq_path, True)
    seq, tgt, lab = d["seq"], d["item"].astype(np.int32), d["label"]
    N, L = seq.shape
    # (a) consecutive items inside the history
    r = rng.integers(0, N, n_pairs)
    t = rng.integers(0, L - 1, n_pairs)
    a, b = seq[r, t], seq[r, t + 1]
    keep = (a > 0) & (b > 0) & (a != b)
    a, b = a[keep], b[keep]
    # (b) last history item -> clicked target item (positives only)
    pos = np.where(lab == 1)[0]
    pos = pos[rng.permutation(len(pos))[: n_pairs // 4]]
    a2, b2 = seq[pos, -1], tgt[pos]
    keep2 = (a2 > 0) & (a2 != b2)
    a = np.concatenate([a, a2[keep2]]); b = np.concatenate([b, b2[keep2]])
    perm = rng.permutation(len(a))
    print(f"{len(a):,} training pairs")
    return a[perm].astype(np.int64), b[perm].astype(np.int64)


def method_contrastive(txt, img, tags, valid, n_items, a):
    import torch, torch.nn as nn, torch.nn.functional as F
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev)
    torch.manual_seed(a.seed)

    X = np.concatenate([standardise(txt, valid), a.w_img * standardise(img, valid)], 1)
    X = torch.tensor(X * np.sqrt(X.shape[1] / 2.0), dtype=torch.float32)  # roughly unit variance
    T = torch.tensor(tags, dtype=torch.long)
    n_tags = int(tags.max()) + 1

    class Tower(nn.Module):
        def __init__(s, in_dim, hid, out_dim, n_tags):
            super().__init__()
            s.tag = nn.Embedding(n_tags, 64, padding_idx=0)
            s.mlp = nn.Sequential(nn.Dropout(0.1), nn.Linear(in_dim, hid), nn.GELU(), nn.LayerNorm(hid))
            s.out = nn.Linear(hid + 64, out_dim)
        def forward(s, x, t):
            tm = (t > 0).float().unsqueeze(-1)
            tv = (s.tag(t) * tm).sum(1) / tm.sum(1).clamp(min=1.0)
            return s.out(torch.cat([s.mlp(x), tv], -1))

    net = Tower(X.shape[1], a.hidden, a.dim, n_tags).to(dev)
    Xd, Td = X.to(dev), T.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)

    pa, pb = sample_pairs(os.path.join(a.data, "train.parquet"), a.n_pairs, a.seed)
    n_hold = min(20000, len(pa) // 50)
    ha, hb = pa[:n_hold], pb[:n_hold]               # hold-out pairs
    pa, pb = pa[n_hold:], pb[n_hold:]
    steps_per_epoch = len(pa) // a.bs
    total = steps_per_epoch * a.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.1)

    def enc(ids):
        ids_t = torch.as_tensor(ids, device=dev)
        return F.normalize(net(Xd[ids_t], Td[ids_t]), dim=-1)

    def nce(ia, ib, tau):
        ea, eb = enc(ia), enc(ib)
        logits = ea @ eb.T / tau
        ids_a = torch.as_tensor(ia, device=dev); ids_b = torch.as_tensor(ib, device=dev)
        dup = (ids_a[:, None] == ids_b[None, :]) & ~torch.eye(len(ia), dtype=torch.bool, device=dev)
        logits = logits.masked_fill(dup, -1e4)      # same item appearing twice is not a negative
        lab = torch.arange(len(ia), device=dev)
        return (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab)) / 2, logits

    @torch.no_grad()
    def holdout():
        net.eval()
        accs = []
        for i in range(0, len(ha) - a.bs + 1, a.bs):
            _, lg = nce(ha[i:i + a.bs], hb[i:i + a.bs], a.tau)
            accs.append((lg.argmax(1) == torch.arange(len(lg), device=dev)).float().mean().item())
        net.train()
        return float(np.mean(accs)) if accs else float("nan")

    print(f"training: {steps_per_epoch} steps/epoch x {a.epochs} epochs, batch {a.bs}")
    step, t0 = 0, time.time()
    net.train()
    for ep in range(a.epochs):
        perm = np.random.permutation(len(pa))
        run = 0.0
        for i in range(steps_per_epoch):
            j = perm[i * a.bs:(i + 1) * a.bs]
            loss, _ = nce(pa[j], pb[j], a.tau)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            run += loss.item(); step += 1
            if step % 200 == 0:
                print(f"  step {step}/{total} loss {run/(i+1):.4f} ({time.time()-t0:.0f}s)")
        print(f"epoch {ep+1} | loss {run/steps_per_epoch:.4f} | hold-out in-batch top-1 acc {holdout():.4f}")

    net.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, n_items, 8192):
            ids = np.arange(i, min(i + 8192, n_items))
            outs.append(enc(ids).cpu().numpy())
    return finalise(np.concatenate(outs), valid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="MicroLens_1M_x2")
    ap.add_argument("--out", default="MicroLens_1M_x2_new")
    ap.add_argument("--method", choices=["pca", "contrastive"], default="pca")
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--w_img", type=float, default=1.0, help="weight of CLIP image block vs BERT text block")
    # contrastive options
    ap.add_argument("--n_pairs", type=int, default=2_000_000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--tau", type=float, default=0.07)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--make_dataset", action="store_true", help="also copy train/valid/test into --out")
    a = ap.parse_args()
    assert a.dim == 128, "the challenge requires 128-d item embeddings"
    np.random.seed(a.seed)

    t0 = time.time()
    info, txt, img, tags, valid, n_items = load_features(a.data)
    print(f"features loaded in {time.time()-t0:.0f}s | items {n_items} | txt {txt.shape} img {img.shape}")

    if a.method == "pca":
        E = method_pca(txt, img, valid, a.dim, a.w_img)
    else:
        E = method_contrastive(txt, img, tags, valid, n_items, a)

    ids = info["item_id"].to_numpy().astype(np.int64)
    new = info.with_columns(
        pl.Series("item_emb_d128", E[ids].astype(np.float64).tolist(), dtype=pl.Array(pl.Float64, 128))
    )
    assert new.shape == info.shape and new["item_id"][0] == 0
    assert float(np.abs(E[0]).sum()) == 0.0, "padding row must stay zero"

    os.makedirs(a.out, exist_ok=True)
    new.write_parquet(os.path.join(a.out, "item_info.parquet"))
    if a.make_dataset:
        for f in ["train.parquet", "valid.parquet", "test_unlabeled.parquet", "test.parquet"]:
            if os.path.exists(os.path.join(a.data, f)):
                shutil.copy(os.path.join(a.data, f), os.path.join(a.out, f))
    print("saved", os.path.join(a.out, "item_info.parquet"),
          "| embedding mean/std:", float(E[valid].mean()), float(E[valid].std()))


if __name__ == "__main__":
    main()
