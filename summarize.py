"""
Tổng hợp kết quả do run_experiments.py tạo ra.

  python summarize.py --dir results/seeds --ref full
  python summarize.py --dir results/cv

In ra:
  - Mỗi biến thể: Accuracy, Macro-F1, Macro-Specificity (trung bình ± độ lệch chuẩn qua các lần chạy)
  - Mỗi lần chạy: CI 95% Wilson cho accuracy, CI 95% bootstrap (10.000 lần) cho macro-F1
  - Giao thức seeds: McNemar (ghép cặp, cùng seed) giữa từng biến thể và biến thể tham chiếu
Lưu bảng vào <dir>/summary_variants.csv và <dir>/summary_runs.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2
from sklearn.metrics import confusion_matrix, f1_score

N_CLASSES = 4


def wilson_ci(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def macro_spec(y, yhat):
    cm = confusion_matrix(y, yhat, labels=range(N_CLASSES))
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    tn = cm.sum() - tp - fp - fn
    return np.mean(tn / (tn + fp))


def bootstrap_f1(y, yhat, n_boot=10000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        vals[b] = f1_score(y[idx], yhat[idx], average="macro", labels=range(N_CLASSES),
                           zero_division=0)
    return np.percentile(vals, [2.5, 97.5])


def mcnemar(y, pred_a, pred_b):
    a_ok, b_ok = pred_a == y, pred_b == y
    n01 = int(np.sum(a_ok & ~b_ok))   # A đúng, B sai
    n10 = int(np.sum(~a_ok & b_ok))   # A sai, B đúng
    if n01 + n10 == 0:
        return n01, n10, 1.0
    if n01 + n10 < 25:               # exact test khi ít cặp bất đồng
        p = binomtest(n01, n01 + n10, 0.5).pvalue
    else:                            # có hiệu chỉnh liên tục
        stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
        p = chi2.sf(stat, 1)
    return n01, n10, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/seeds")
    ap.add_argument("--ref", default="full")
    ap.add_argument("--n_boot", type=int, default=10000)
    args = ap.parse_args()
    d = Path(args.dir)
    if not d.is_dir():
        raise SystemExit(f"Không thấy thư mục '{d.resolve()}'. "
                         f"Hãy chạy run_experiments.py trước, hoặc chỉ đúng --dir (results/seeds hoặc results/cv).")

    files = sorted(f for f in d.glob("*.csv")
                   if not f.stem.endswith("_history") and not f.stem.startswith(("runs", "summary")))
    if not files:
        found = sorted(p.name for p in d.iterdir())
        raise SystemExit(f"Không có file kết quả (<variant>_seedN.csv hoặc <variant>_foldN.csv) trong "
                         f"'{d.resolve()}'.\nNội dung thư mục: {found or '(trống)'}\n"
                         f"Có thể run_experiments.py chưa chạy xong lần nào, hoặc --dir sai.")
    rows, preds = [], {}
    for f in files:
        variant, tag = f.stem.rsplit("_", 1)
        df = pd.read_csv(f).sort_values("index")
        y, yhat = df["label"].values, df["pred"].values
        k, n = int((y == yhat).sum()), len(y)
        lo, hi = wilson_ci(k, n)
        f1lo, f1hi = bootstrap_f1(y, yhat, args.n_boot)
        rows.append({
            "variant": variant, "run": tag, "n_test": n,
            "acc": k / n, "acc_ci_lo": lo, "acc_ci_hi": hi,
            "macro_f1": f1_score(y, yhat, average="macro"),
            "f1_ci_lo": f1lo, "f1_ci_hi": f1hi,
            "macro_spec": macro_spec(y, yhat),
        })
        preds[(variant, tag)] = (y, yhat)

    runs = pd.DataFrame(rows)
    runs.to_csv(d / "summary_runs.csv", index=False)

    agg = runs.groupby("variant").agg(
        n_runs=("acc", "size"),
        acc_mean=("acc", "mean"), acc_std=("acc", "std"),
        f1_mean=("macro_f1", "mean"), f1_std=("macro_f1", "std"),
        spec_mean=("macro_spec", "mean"), spec_std=("macro_spec", "std"),
    ).reset_index()
    agg.to_csv(d / "summary_variants.csv", index=False)

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print("\n=== Từng lần chạy ===")
    print((runs.set_index(["variant", "run"]).drop(columns="n_test") * 100).round(2))
    print("\n=== Theo biến thể (trung bình ± std, %) ===")
    for _, r in agg.iterrows():
        print(f"{r.variant:15s} n={r.n_runs}  acc={100 * r.acc_mean:.2f} ± {100 * (r.acc_std or 0):.2f}  "
              f"macroF1={100 * r.f1_mean:.2f} ± {100 * (r.f1_std or 0):.2f}  "
              f"macroSpec={100 * r.spec_mean:.2f} ± {100 * (r.spec_std or 0):.2f}")

    # McNemar ghép cặp: chỉ có nghĩa khi cùng test set (giao thức seeds, hoặc cùng fold)
    ref_runs = {tag: v for (var, tag), v in preds.items() if var == args.ref}
    if ref_runs:
        print(f"\n=== McNemar so với '{args.ref}' (cùng run/test set) ===")
        print("n01 = ref đúng & biến thể sai; n10 = ref sai & biến thể đúng")
        for (var, tag), (y, yhat) in sorted(preds.items()):
            if var == args.ref or tag not in ref_runs:
                continue
            y_ref, yhat_ref = ref_runs[tag]
            assert np.array_equal(y, y_ref), "Hai lần chạy không cùng test set"
            n01, n10, p = mcnemar(y, yhat_ref, yhat)
            print(f"{var:15s} {tag:8s} n01={n01:3d} n10={n10:3d} p={p:.4f}")


if __name__ == "__main__":
    main()