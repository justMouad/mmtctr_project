"""
MM-CTR Challenge - Task 2 (CTR model on fixed multimodal embeddings)
Single neural network, trained end-to-end, DIN-style target attention over the
user's 64-item history, using ONLY the provided features:
  user_id, item_seq, item_id, likes_level, views_level, item_tags, item_emb_d128

Usage (PowerShell, from the folder that contains MicroLens_1M_x2):
  pip install torch polars scikit-learn numpy
  python task2_ctr.py --data MicroLens_1M_x2 --epochs 6
Quick smoke test:
  python task2_ctr.py --data MicroLens_1M_x2 --max_rows 200000 --epochs 1
"""
import argparse, copy, os, time, zipfile
import numpy as np
import polars as pl
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from data_utils import read_split


def col_to_2d(series, dtype):
    arr = series.to_numpy()
    if arr.ndim != 2:  # fallback if polars returns an object array
        arr = np.stack(list(arr))
    return arr.astype(dtype)


def load_split(path, has_label):
    return read_split(path, has_label)


def take(d, n):
    return {k: v[:n] for k, v in d.items()}


class Net(nn.Module):
    def __init__(self, n_users, n_items, n_tags, mm, tags, d=64, use_user=True, drop=0.2):
        super().__init__()
        self.use_user = use_user
        self.d = d
        self.user = nn.Embedding(n_users, 32)
        self.item = nn.Embedding(n_items, d, padding_idx=0)
        self.tag = nn.Embedding(n_tags, d, padding_idx=0)
        self.likes = nn.Embedding(12, 8)
        self.views = nn.Embedding(12, 8)
        # frozen multimodal embeddings (provided, 128-d) + tags as buffers
        self.register_buffer("mm", torch.tensor(mm, dtype=torch.float32))
        self.register_buffer("tags", torch.tensor(tags, dtype=torch.long))
        self.mm_proj = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, d), nn.ReLU(), nn.Linear(d, d))
        self.att = nn.Sequential(nn.Linear(4 * d, 80), nn.ReLU(), nn.Linear(80, 1))
        in_dim = 32 + 4 * d + 16
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 512), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, 1),
        )

    def rep(self, ids):
        x = self.item(ids) + self.mm_proj(self.mm[ids])
        t = self.tags[ids]                       # (..., 5)
        tm = (t > 0).float().unsqueeze(-1)
        tv = (self.tag(t) * tm).sum(-2) / tm.sum(-2).clamp(min=1.0)
        return x + tv

    def forward(self, user, seq, item, likes, views):
        q = self.rep(item)                       # (B, d)
        k = self.rep(seq)                        # (B, L, d)
        mask = (seq > 0).float()                 # (B, L)
        qe = q.unsqueeze(1).expand_as(k)
        s = self.att(torch.cat([qe, k, qe - k, qe * k], -1)).squeeze(-1)
        s = s.masked_fill(mask == 0, -1e9)
        w = torch.softmax(s, -1) * mask
        w = w / w.sum(-1, keepdim=True).clamp(min=1e-9)
        din = (w.unsqueeze(-1) * k).sum(1)       # (B, d)
        mean = (k * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1.0)
        u = self.user(user)
        if not self.use_user:
            u = u * 0
        z = torch.cat([u, q, din, mean, q * din, self.likes(likes), self.views(views)], -1)
        return self.mlp(z).squeeze(-1)


def batches(d, idx, bs, dev):
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        yield (
            torch.from_numpy(d["user"][j]).to(dev),
            torch.from_numpy(d["seq"][j]).long().to(dev),
            torch.from_numpy(d["item"][j]).to(dev),
            torch.from_numpy(d["likes"][j]).to(dev),
            torch.from_numpy(d["views"][j]).to(dev),
            j,
        )


@torch.no_grad()
def predict(model, d, dev, bs=8192):
    model.eval()
    out = []
    for u, s, it, l, v, _ in batches(d, np.arange(len(d["item"])), bs, dev):
        out.append(torch.sigmoid(model(u, s, it, l, v)).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="MicroLens_1M_x2")
    ap.add_argument("--out", default="submission")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-6)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--drop", type=float, default=0.2)
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--no_user", action="store_true", help="drop user_id embedding")
    ap.add_argument("--max_rows", type=int, default=0, help="subsample train for a quick test")
    ap.add_argument("--col_name", default="Task2", help="prediction column name in the csv")
    ap.add_argument("--seed", type=int, default=2025)
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", dev)

    t0 = time.time()
    info = pl.read_parquet(os.path.join(a.data, "item_info.parquet"))
    ids = info["item_id"].to_numpy().astype(np.int64)
    n_items = int(ids.max()) + 1
    mm = np.zeros((n_items, 128), np.float32)
    mm[ids] = col_to_2d(info["item_emb_d128"], np.float32)
    tags = np.zeros((n_items, 5), np.int64)
    tags[ids] = col_to_2d(info["item_tags"], np.int64)
    n_tags = int(tags.max()) + 1

    tr = load_split(os.path.join(a.data, "train.parquet"), True)
    va = load_split(os.path.join(a.data, "valid.parquet"), True)
    test_file = next((f for f in ("test_unlabeled.parquet", "test.parquet") if os.path.exists(os.path.join(a.data, f))), None)
    assert test_file, f"no test_unlabeled.parquet or test.parquet in {a.data}"
    te = load_split(os.path.join(a.data, test_file), False)
    if a.max_rows:
        tr = take(tr, a.max_rows)
    n_users = int(max(tr["user"].max(), va["user"].max(), te["user"].max())) + 1
    print(f"loaded in {time.time()-t0:.0f}s | train {len(tr['item'])} valid {len(va['item'])} "
          f"test {len(te['item'])} | users {n_users} items {n_items} tags {n_tags}")
    print("train positive rate:", tr["label"].mean())
    top = max(int(tr["seq"].max()), int(va["seq"].max()), int(te["seq"].max()), int(tr["item"].max()))
    assert top < n_items, f"item id {top} is larger than item_info.parquet ({n_items} rows): data and item_info do not match"

    model = Net(n_users, n_items, n_tags, mm, tags, a.dim, not a.no_user, a.drop).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(a.epochs, 1))
    lossf = nn.BCEWithLogitsLoss()

    best_auc, best_state, bad = 0.0, None, 0
    n = len(tr["item"])
    for ep in range(1, a.epochs + 1):
        model.train()
        perm = np.random.permutation(n)
        tot, cnt, t1 = 0.0, 0, time.time()
        for u, s, it, l, v, j in batches(tr, perm, a.bs, dev):
            y = torch.from_numpy(tr["label"][j]).to(dev)
            loss = lossf(model(u, s, it, l, v), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(j); cnt += len(j)
        sched.step()
        auc = roc_auc_score(va["label"], predict(model, va, dev))
        print(f"epoch {ep} | train loss {tot/cnt:.4f} | valid AUC {auc:.5f} | {time.time()-t1:.0f}s")
        if auc > best_auc:
            best_auc, bad = auc, 0
            best_state = copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()})
        else:
            bad += 1
            if bad >= a.patience:
                print("early stopping"); break

    model.load_state_dict(best_state)
    print(f"best valid AUC: {best_auc:.5f}")

    p = predict(model, te, dev)
    os.makedirs(a.out, exist_ok=True)
    csv_path = os.path.join(a.out, "prediction.csv")
    pl.DataFrame({"ID": te["ID"], a.col_name: p}).write_csv(csv_path)
    zip_path = os.path.join(a.out, "submission.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(csv_path, "prediction.csv")
    print("wrote", csv_path, "and", zip_path)


if __name__ == "__main__":
    main()
