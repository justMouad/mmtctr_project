"""
data_utils.py - reads the MM-CTR parquet splits in BOTH layouts found in the wild:

  layout A (official MicroLens_1M_MMCTR / x1 as described in its README):
      train/valid: user_id, item_seq (Array[64], left-padded with 0), item_id, likes_level, views_level, label
      test       : ID + the same columns without label
  layout B (reczoo/MicroLens_1M_x2 as downloaded from ModelScope):
      user_id, item_id, timestamp, hist_seq (variable-length List), hist_seq_ts, label, likes_level, views_level
      (test has no ID column -> ID = row number)

Output: dict of numpy arrays, with seq always (N, 64) int32, oldest -> newest, left-padded with 0.
"""
import numpy as np
import polars as pl

L = 64


def col_to_2d(series, dtype):
    arr = series.to_numpy()
    if arr.ndim != 2:
        arr = np.stack(list(arr))
    return arr.astype(dtype)


def lists_to_fixed(flat, lens, L=L, ascending=True):
    """flat: all list elements concatenated (empty/null lists contribute ONE 0, as polars explode does);
    lens: original list lengths. Returns (n, L) int32, keeping the L most recent items, left-padded."""
    n = len(lens)
    lens_eff = np.maximum(lens, 1)
    total = int(lens_eff.sum())
    assert len(flat) == total, f"flat has {len(flat)} items, expected {total}"
    starts = np.cumsum(lens_eff) - lens_eff
    rows = np.repeat(np.arange(n), lens_eff)
    pos = np.arange(total) - np.repeat(starts, lens_eff)
    age = (np.repeat(lens_eff, lens_eff) - 1 - pos) if ascending else pos   # 0 = most recent
    m = age < L
    out = np.zeros((n, L), np.int32)
    out[rows[m], L - 1 - age[m]] = flat[m]
    return out


def detect_ascending(df):
    """True if hist_seq is ordered oldest -> newest (checked with hist_seq_ts when available)."""
    if "hist_seq_ts" not in df.columns:
        return True
    ts = df["hist_seq_ts"].head(5000)
    n = ts.list.len().fill_null(0).to_numpy()
    first = ts.list.first().to_numpy().astype(np.float64)
    last = ts.list.last().to_numpy().astype(np.float64)
    ok = (n > 1) & ~np.isnan(first) & ~np.isnan(last)
    if ok.sum() == 0:
        return True
    frac = float((last[ok] >= first[ok]).mean())
    print(f"history order check: {frac:.1%} of rows are oldest->newest ->", "ascending" if frac >= 0.5 else "DESCENDING (will be reversed)")
    return frac >= 0.5


def seq_from_df(df, L=L, chunk=200_000):
    if "item_seq" in df.columns:                       # layout A, already fixed size
        return col_to_2d(df["item_seq"], np.int32)
    if "hist_seq" not in df.columns:
        raise KeyError(f"no 'item_seq' or 'hist_seq' column; columns are {df.columns}")
    col = df["hist_seq"]
    asc = detect_ascending(df)
    out = np.zeros((len(df), L), np.int32)
    for s in range(0, len(df), chunk):                 # chunked to keep RAM low
        part = col.slice(s, chunk)
        lens = part.list.len().fill_null(0).to_numpy().astype(np.int64)
        flat = part.explode().fill_null(0).to_numpy().astype(np.int64)
        out[s:s + len(part)] = lists_to_fixed(flat, lens, L, asc)
    return out


def read_split(path, has_label):
    df = pl.read_parquet(path)
    print(f"{path}: {df.shape[0]:,} rows, columns = {df.columns}")
    out = {
        "user": df["user_id"].to_numpy().astype(np.int64),
        "seq": seq_from_df(df),
        "item": df["item_id"].to_numpy().astype(np.int64),
        "likes": df["likes_level"].to_numpy().astype(np.int64),
        "views": df["views_level"].to_numpy().astype(np.int64),
    }
    if has_label:
        out["label"] = df["label"].to_numpy().astype(np.float32)
    elif "ID" in df.columns:
        out["ID"] = df["ID"].to_numpy()
    else:
        print("WARNING: test file has no ID column; using row number 0..N-1 as ID. "
              "Check this against the sample submission before uploading.")
        out["ID"] = np.arange(df.shape[0], dtype=np.int64)
    return out
