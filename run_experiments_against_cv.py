"""
Chạy lại thí nghiệm với BỘ SIÊU THAM SỐ CỐ ĐỊNH (kết quả Optuna trong notebook),
để đo độ biến thiên và làm ablation. Quy trình huấn luyện giống hệt cell
`train_final_and_test` của notebook: Adam(betas=(0.9, 0.99)), CrossEntropy,
80 epoch, không validation, lấy mô hình ở epoch cuối.

Hai giao thức:
  --protocol seeds : giữ ĐÚNG phép chia test của bài (train_test_split, random_state=42),
                     đổi seed huấn luyện -> đo biến thiên do khởi tạo/thứ tự batch,
                     và cho phép so sánh ghép cặp (McNemar) giữa các biến thể trên CÙNG test set.
  --protocol cv    : 5-fold cross-validation phân tầng trên toàn bộ dữ liệu
                     -> đo biến thiên do cách chia dữ liệu.

Mỗi lần chạy lưu dự đoán từng mẫu vào results/<protocol>/<variant>_<tag>.csv;
dùng summarize.py để tổng hợp.

Ví dụ:
  python run_experiments.py --protocol seeds --variants full --seeds 0 1 2 3 4
  python run_experiments.py --protocol seeds --variants no_transformer no_se single_conv15 branch_bn --seeds 0 1 2
  python run_experiments.py --protocol cv --variants full --folds 5
"""
import argparse
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader

from ablation_models import VARIANTS, AblationModel
from Chapman import ChapmanTestDataset, ChapmanTrainDataset

# Siêu tham số tốt nhất từ Optuna (notebook, cell 26) - GIỮ CỐ ĐỊNH
BEST_PARAMS = {
    "lr": 0.00014401199502005196,
    "batch_size": 32,
    "weight_decay": 1.7200095601516344e-06,
    "dropout_rate": 0.23290794820163344,
    "kernel_sizes": "9_11_15",
    "upcoming_kernel_size": 23,
    "out_channels": 512,
    "num_se_res_blocks": 6,
    "reduction": 8,
    "n_heads": 32,
    "attention_num_layers": 3,
}
SPLIT_SEED = 42  # seed chia train/test của bài báo


def set_seed(seed):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_loader(df, train, batch_size, seed):
    ds = ChapmanTrainDataset(df) if train else ChapmanTestDataset(df)
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=train, generator=g if train else None,
                      num_workers=0, pin_memory=torch.cuda.is_available())


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, labels, probs = [], [], []
    for x, y in loader:
        out = model(x.to(device))
        probs.append(torch.softmax(out, 1).cpu().numpy())
        preds.append(out.argmax(1).cpu().numpy())
        labels.append(y.long().numpy())
    return np.concatenate(labels), np.concatenate(preds), np.concatenate(probs)


def train_and_test(train_df, test_df, test_index, variant, seed, epochs, device, out_csv):
    set_seed(seed)
    p = BEST_PARAMS
    model = AblationModel(p, variant).to(device)
    n_params = sum(t.numel() for t in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=p["lr"],
                           weight_decay=p["weight_decay"], betas=(0.9, 0.99))
    loss_fn = torch.nn.CrossEntropyLoss()
    train_loader = make_loader(train_df, True, p["batch_size"], seed)
    test_loader = make_loader(test_df, False, p["batch_size"], seed)

    history = []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        tot, correct, n = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device).long()
            opt.zero_grad(set_to_none=True)
            out = model(x)
            loss = loss_fn(out, y)
            loss.backward()
            opt.step()
            tot += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += y.size(0)
        history.append({"epoch": ep + 1, "train_loss": tot / n, "train_acc": correct / n})
        print(f"  [{variant} | {out_csv.stem}] epoch {ep + 1}/{epochs} "
              f"loss={tot / n:.4f} acc={100 * correct / n:.2f}%", flush=True)
    train_time = time.time() - t0

    y, yhat, prob = predict(model, test_loader, device)
    acc = (y == yhat).mean()
    print(f"==> {variant} {out_csv.stem}: test acc = {100 * acc:.2f}%  "
          f"(params={n_params:,}, {train_time / 60:.1f} min)", flush=True)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"index": test_index, "label": y, "pred": yhat})
    for k in range(prob.shape[1]):
        df[f"p{k}"] = prob[:, k]
    df.to_csv(out_csv, index=False)
    pd.DataFrame(history).to_csv(out_csv.with_name(out_csv.stem + "_history.csv"), index=False)
    with open(out_csv.parent / "runs.csv", "a") as f:
        if f.tell() == 0:
            f.write("variant,tag,seed,acc,n_params,train_min\n")
        f.write(f"{variant},{out_csv.stem.rsplit('_', 1)[1]},{seed},{acc:.6f},{n_params},{train_time / 60:.2f}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/chapman/csv/raw.csv")
    ap.add_argument("--protocol", choices=["seeds", "cv"], default="seeds")
    ap.add_argument("--variants", nargs="+", default=["full"], choices=VARIANTS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = pd.read_csv(args.data, header=None)
    data = data.reset_index(drop=True)
    labels = data.iloc[:, 0].values
    out_dir = Path(args.out) / args.protocol

    for variant in args.variants:
        if args.protocol == "seeds":
            train_df, test_df = train_test_split(data, test_size=0.2, random_state=SPLIT_SEED)
            for seed in args.seeds:
                out_csv = out_dir / f"{variant}_seed{seed}.csv"
                if out_csv.exists():
                    print(f"Bỏ qua {out_csv} (đã có)")
                    continue
                train_and_test(train_df, test_df, test_df.index.values, variant, seed,
                               args.epochs, device, out_csv)
        else:
            skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=SPLIT_SEED)
            for k, (tr, te) in enumerate(skf.split(data, labels)):
                out_csv = out_dir / f"{variant}_fold{k}.csv"
                if out_csv.exists():
                    print(f"Bỏ qua {out_csv} (đã có)")
                    continue
                train_and_test(data.iloc[tr], data.iloc[te], te, variant, SPLIT_SEED,
                               args.epochs, device, out_csv)


if __name__ == "__main__":
    main()
