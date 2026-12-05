"""
make_report.py - logging helpers + results report for the MM-CTR project.

1) In Colab/notebook, run commands through run() so their output is saved in logs/<name>.log:
       from make_report import run, sh
       run("task2_full", ["task2_ctr.py", "--data", DATA, "--epochs", "6", "--out", "sub_task2"])
2) Build the report from the logs and output folders:
       python make_report.py --logs logs --subs sub_task2 sub_pca --embs emb_pca emb_con --out report
   -> report/report.html (self-contained, with charts) and report/report.md

The report only states what is found in the logs / files. Nothing is invented.
"""
import argparse, base64, datetime, glob, html, io, os, re, subprocess, sys

# ------------------------------------------------------------------ running + logging
def sh(cmd):
    """Run a shell command and stream its output into the notebook cell."""
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="")
    p.wait()
    return p.returncode


def run(name, args, log_dir="logs"):
    """Run `python -u <args>` streaming the output AND saving it to logs/<name>.log."""
    os.makedirs(log_dir, exist_ok=True)
    cmd = [sys.executable, "-u"] + [str(a) for a in args]
    path = os.path.join(log_dir, name + ".log")
    with open(path, "w", encoding="utf-8") as f:
        f.write("CMD: " + " ".join(cmd) + "\n")
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            print(line, end="")
            f.write(line); f.flush()
        p.wait()
        f.write(f"EXIT CODE: {p.returncode}\n")
    return p.returncode


# ------------------------------------------------------------------------ log parsing
RE_CMD = re.compile(r"^CMD: (.*)$", re.M)
RE_EXIT = re.compile(r"^EXIT CODE: (-?\d+)$", re.M)
RE_DEV = re.compile(r"device: (\S+)")
RE_SIZES = re.compile(r"train (\d+) valid (\d+) test (\d+) \| users (\d+) items (\d+) tags (\d+)")
RE_POS = re.compile(r"train positive rate: ([\d.]+)")
RE_EP = re.compile(r"epoch (\d+) \| train loss ([\d.]+) \| valid AUC ([\d.]+) \| (\d+)s")
RE_BEST = re.compile(r"best valid AUC: ([\d.]+)")
RE_T1EP = re.compile(r"epoch (\d+) \| loss ([\d.]+) \| hold-out in-batch top-1 acc ([\d.]+|nan)")
RE_PCA = re.compile(r"PCA explained variance: ([\d.]+)")
RE_PAIRS = re.compile(r"([\d,]+) training pairs")
RE_SAVED = re.compile(r"saved (\S+) \| embedding mean/std: (\S+) (\S+)")


def parse_log(path):
    txt = open(path, encoding="utf-8", errors="replace").read()
    r = {"name": os.path.splitext(os.path.basename(path))[0], "path": path}
    m = RE_CMD.search(txt);  r["cmd"] = m.group(1) if m else ""
    m = RE_EXIT.search(txt); r["exit"] = int(m.group(1)) if m else None
    m = RE_DEV.search(txt);  r["device"] = m.group(1) if m else "?"
    m = RE_SIZES.search(txt)
    r["sizes"] = dict(zip(["train", "valid", "test", "users", "items", "tags"], map(int, m.groups()))) if m else {}
    m = RE_POS.search(txt);  r["pos_rate"] = float(m.group(1)) if m else None
    r["epochs"] = [dict(epoch=int(a), loss=float(b), auc=float(c), secs=int(d)) for a, b, c, d in RE_EP.findall(txt)]
    m = RE_BEST.search(txt); r["best_auc"] = float(m.group(1)) if m else None
    r["early_stop"] = "early stopping" in txt
    r["t1_epochs"] = [dict(epoch=int(a), loss=float(b), acc=float(c)) for a, b, c in RE_T1EP.findall(txt)]
    m = RE_PCA.search(txt);  r["pca_var"] = float(m.group(1)) if m else None
    m = RE_PAIRS.search(txt); r["pairs"] = m.group(1) if m else None
    m = RE_SAVED.search(txt)
    r["saved"] = dict(path=m.group(1), mean=m.group(2), std=m.group(3)) if m else None
    r["traceback"] = "Traceback (most recent call last)" in txt
    if r["epochs"] or r["best_auc"] is not None:
        r["kind"] = "ctr"
    elif r["t1_epochs"] or r["pca_var"] is not None or r["saved"]:
        r["kind"] = "embedding"
    else:
        r["kind"] = "other"
    return r


def opt(cmd, flag, default="default"):
    m = re.search(re.escape(flag) + r"\s+(\S+)", cmd)
    return m.group(1) if m else default


# --------------------------------------------------------------- output-file checks
def check_submission(folder, expected_rows=379142):
    p = os.path.join(folder, "prediction.csv")
    if not os.path.exists(p):
        return None
    import polars as pl
    df = pl.read_csv(p)
    col = [c for c in df.columns if c != "ID"]
    out = {"folder": folder, "rows": df.shape[0], "columns": ", ".join(df.columns),
           "unique_ids": df["ID"].n_unique() if "ID" in df.columns else None,
           "zip": os.path.exists(os.path.join(folder, "submission.zip"))}
    if col:
        s = df[col[0]]
        out.update(nulls=int(s.null_count()), min=float(s.min()), max=float(s.max()), mean=float(s.mean()))
    out["rows_ok"] = df.shape[0] == expected_rows
    return out


def check_embeddings(folder):
    p = os.path.join(folder, "item_info.parquet")
    if not os.path.exists(p):
        return None
    import numpy as np, polars as pl
    df = pl.read_parquet(p)
    E = df["item_emb_d128"].to_numpy()
    if E.ndim != 2:
        E = np.stack(list(E))
    real = E[1:]
    return {"folder": folder, "rows": df.shape[0], "dim": E.shape[1],
            "padding_row_zero": bool(np.abs(E[0]).sum() == 0),
            "nan": int(np.isnan(E).sum()), "mean": float(real.mean()), "std": float(real.std()),
            "first_id_is_0": int(df["item_id"][0]) == 0}


# ------------------------------------------------------------------------- rendering
class Report:
    def __init__(self, title):
        self.title, self.md, self.ht = title, [f"# {title}\n"], [f"<h1>{html.escape(title)}</h1>"]

    def h(self, t, lvl=2):
        self.md.append(f"\n{'#'*lvl} {t}\n"); self.ht.append(f"<h{lvl}>{html.escape(t)}</h{lvl}>")

    def p(self, t):
        self.md.append(t + "\n"); self.ht.append(f"<p>{html.escape(t)}</p>")

    def code(self, t):
        self.md.append(f"```\n{t}\n```\n"); self.ht.append(f"<pre>{html.escape(t)}</pre>")

    def table(self, headers, rows):
        if not rows:
            return
        rows = [[("" if c is None else str(c)) for c in r] for r in rows]
        self.md.append("| " + " | ".join(headers) + " |\n|" + "---|" * len(headers))
        self.md.extend("| " + " | ".join(r) + " |" for r in rows); self.md.append("")
        th = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
        tr = "".join("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in r) + "</tr>" for r in rows)
        self.ht.append(f"<table><tr>{th}</tr>{tr}</table>")

    def image(self, png_bytes, md_path, alt):
        with open(md_path, "wb") as f:
            f.write(png_bytes)
        self.md.append(f"![{alt}]({os.path.basename(md_path)})\n")
        b64 = base64.b64encode(png_bytes).decode()
        self.ht.append(f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{b64}">')

    def save(self, out):
        os.makedirs(out, exist_ok=True)
        css = ("body{font-family:Arial,Helvetica,sans-serif;max-width:980px;margin:30px auto;padding:0 16px;color:#222}"
               "table{border-collapse:collapse;margin:12px 0;font-size:14px}th,td{border:1px solid #ccc;padding:6px 10px;text-align:left}"
               "th{background:#f2f2f2}pre{background:#f6f6f6;padding:10px;overflow-x:auto}img{max-width:100%}")
        open(os.path.join(out, "report.md"), "w", encoding="utf-8").write("\n".join(self.md))
        open(os.path.join(out, "report.html"), "w", encoding="utf-8").write(
            f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(self.title)}</title>"
            f"<style>{css}</style></head><body>{''.join(self.ht)}</body></html>")


def plot_png(series, xlabel, ylabel, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, xs, ys in series:
        ax.plot(xs, ys, marker="o", label=label)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title); ax.grid(alpha=.3); ax.legend()
    buf = io.BytesIO(); fig.tight_layout(); fig.savefig(buf, format="png", dpi=130); plt.close(fig)
    return buf.getvalue()


# --------------------------------------------------------------------------- main
def build(args):
    os.makedirs(args.out, exist_ok=True)
    runs = [parse_log(p) for p in sorted(glob.glob(os.path.join(args.logs, "*.log")))]
    ctr = [r for r in runs if r["kind"] == "ctr"]
    emb = [r for r in runs if r["kind"] == "embedding"]
    other = [r for r in runs if r["kind"] == "other"]

    R = Report("MM-CTR Challenge - Results Report")
    R.p(f"Generated: {datetime.datetime.now():%Y-%m-%d %H:%M}. "
        f"Challenge: https://erel-mir.github.io/challenge/mmctr-track2/ (metric: AUC). "
        f"All numbers below are read from the run logs in '{args.logs}' and the output folders.")

    # ---- overview
    R.h("1. Summary")
    rows = []
    for r in ctr:
        rows.append([r["name"], "CTR model (Task 2 / proxy)", r["best_auc"] if r["best_auc"] is not None else "n/a", r["device"],
                     "failed" if r["traceback"] or (r["exit"] not in (0, None)) else "ok"])
    for r in emb:
        rows.append([r["name"], f"Embeddings ({opt(r['cmd'], '--method')})", "-", r["device"],
                     "failed" if r["traceback"] or (r["exit"] not in (0, None)) else "ok"])
    R.table(["run", "type", "best valid AUC", "device", "status"], rows)
    best = max((r for r in ctr if r["best_auc"] is not None), key=lambda r: r["best_auc"], default=None)
    if best:
        R.p(f"Best validation AUC: {best['best_auc']:.5f} (run '{best['name']}').")
    else:
        R.p("No finished CTR training run found in the logs yet.")

    # ---- CTR runs
    if ctr:
        R.h("2. CTR model runs (Task 2, or stand-in model used to compare embeddings)")
        R.p("Note: task2_ctr.py is my own CTR model. For a real Task 1 submission the organizers' fixed CTR model "
            "(Codabench starting kit) must be used; AUC from this stand-in is only for comparing runs with each other.")
        cfg = []
        for r in ctr:
            c = r["cmd"]
            cfg.append([r["name"], opt(c, "--data").split("/")[-1], opt(c, "--epochs"), opt(c, "--dim", "64"),
                        opt(c, "--drop", "0.2"), opt(c, "--lr", "0.001"), opt(c, "--bs", "4096"),
                        "yes" if "--no_user" in c else "no", opt(c, "--max_rows", "all")])
        R.table(["run", "data folder", "epochs", "dim", "dropout", "lr", "batch", "no_user", "train rows"], cfg)
        for r in ctr:
            R.h(f"Run: {r['name']}", 3)
            if r["sizes"]:
                s = r["sizes"]
                R.p(f"Rows - train {s['train']:,}, valid {s['valid']:,}, test {s['test']:,}; users {s['users']:,}, "
                    f"items {s['items']:,}, tags {s['tags']:,}. Train positive rate: {r['pos_rate']}.")
            R.table(["epoch", "train loss", "valid AUC", "seconds"],
                    [[e["epoch"], f"{e['loss']:.4f}", f"{e['auc']:.5f}", e["secs"]] for e in r["epochs"]])
            if r["best_auc"] is not None:
                R.p(f"Best valid AUC: {r['best_auc']:.5f}" + (" (stopped early)" if r["early_stop"] else "") + ".")
            if r["traceback"]:
                R.p("WARNING: a Python traceback was found in this log - the run may have failed.")
        png = plot_png([(r["name"], [e["epoch"] for e in r["epochs"]], [e["auc"] for e in r["epochs"]])
                        for r in ctr if r["epochs"]], "epoch", "valid AUC", "Validation AUC per epoch")
        if png:
            R.image(png, os.path.join(args.out, "auc_curves.png"), "Validation AUC per epoch")

    # ---- embedding runs
    if emb:
        R.h("3. Embedding runs (Task 1)")
        rows = []
        for r in emb:
            c, meth = r["cmd"], opt(r["cmd"], "--method")
            last = r["t1_epochs"][-1]["acc"] if r["t1_epochs"] else None
            rows.append([r["name"], meth, opt(c, "--w_img", "1.0"),
                         r["pca_var"] if meth == "pca" else f"pairs={r['pairs']}, epochs={opt(c, '--epochs', '2')}, tau={opt(c, '--tau', '0.07')}",
                         last if last is not None else "-"])
        R.table(["run", "method", "w_img", "details", "last hold-out top-1 acc"], rows)
        png = plot_png([(r["name"], [e["epoch"] for e in r["t1_epochs"]], [e["acc"] for e in r["t1_epochs"]])
                        for r in emb if r["t1_epochs"]], "epoch", "hold-out in-batch top-1 acc", "Contrastive training hold-out accuracy")
        if png:
            R.image(png, os.path.join(args.out, "task1_holdout.png"), "Task 1 hold-out accuracy")

    # ---- embedding files
    es = []
    for f in args.embs:
        try:
            c = check_embeddings(f)
        except Exception as ex:
            c = None; R.p(f"Could not read embeddings in '{f}': {ex}")
        if c:
            es.append([c["folder"], c["rows"], c["dim"], c["first_id_is_0"], c["padding_row_zero"], c["nan"],
                       f"{c['mean']:.3f}", f"{c['std']:.3f}"])
    if es:
        R.h("4. Embedding file checks (item_info.parquet)")
        R.table(["folder", "rows", "dim", "item_id 0 first", "padding row = 0", "NaN count", "mean", "std"], es)
        R.p("Expected: dim 128, padding row zero, no NaN, same row count as the original item_info.parquet (91,718).")

    # ---- submission files
    ss = []
    for f in args.subs:
        try:
            c = check_submission(f)
        except Exception as ex:
            c = None; R.p(f"Could not read submission in '{f}': {ex}")
        if c:
            ss.append([c["folder"], c["rows"], "yes" if c["rows_ok"] else "NO (expected 379,142)", c["columns"], c["unique_ids"],
                       c.get("nulls"), f"{c.get('min', float('nan')):.4f}", f"{c.get('max', float('nan')):.4f}",
                       f"{c.get('mean', float('nan')):.4f}", "yes" if c["zip"] else "no"])
    if ss:
        R.h("5. Submission file checks (prediction.csv)")
        R.table(["folder", "rows", "row count ok", "columns", "unique IDs", "nulls", "min pCTR", "max pCTR", "mean pCTR", "submission.zip"], ss)
        R.p("Before uploading to Codabench, compare the column names with the sample submission from the starting kit.")

    if other:
        R.h("6. Other logs")
        R.table(["log", "command"], [[r["name"], r["cmd"]] for r in other])

    R.h("7. Notes and limits")
    R.p("Validation AUC is measured on valid.parquet (10,000 rows), so small differences between runs can be noise. "
        "The leaderboard AUC on the test set may differ. Task 1 must finally be scored with the organizers' official fixed CTR model.")
    R.save(args.out)
    print(f"Report written to {args.out}/report.html and {args.out}/report.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="logs")
    ap.add_argument("--subs", nargs="*", default=[], help="folders containing prediction.csv")
    ap.add_argument("--embs", nargs="*", default=[], help="folders containing a new item_info.parquet")
    ap.add_argument("--out", default="report")
    build(ap.parse_args())
