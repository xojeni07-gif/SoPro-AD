"""End-to-end MVTec LOCO AD evaluation script for SoPro-AD.

Reuses frozen official EfficientAD / PUAD checkpoints without retraining or extra backbones.
Strict zero-leakage protocol:
  - Spherical K-means++ prototypes and Ledoit-Wolf shrinkage covariance are fitted on train/good only.
  - Quantile normalization bounds and z-score standardization stats are fitted on validation/good only.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from sopro_ad import (
    QuantileContrastScorer,
    SphericalSoftPrototypeProportion,
    ValidationCalibrator,
    mahalanobis_ledoit_wolf,
)

CATEGORIES = [
    "breakfast_box",
    "juice_bottle",
    "pushpins",
    "screw_bag",
    "splicing_connectors",
]


def compute_metrics(y_test: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    overall = float(roc_auc_score(y_test > 0, scores)) * 100.0
    m_la = y_test != 2
    la = float(roc_auc_score(y_test[m_la] > 0, scores[m_la])) * 100.0
    m_sa = y_test != 1
    sa = float(roc_auc_score(y_test[m_sa] > 0, scores[m_sa])) * 100.0
    return {
        "LA": la,
        "SA": sa,
        "Mean": 0.5 * (la + sa),
        "Overall": overall,
    }


@torch.inference_mode()
def extract_single_pass(net, imgs: torch.Tensor, batch_size: int = 32, device: str = "cuda"):
    """Single forward pass extracting native 56x56 error maps and first-half Student features."""
    loc_list, glob_list, feat_list = [], [], []
    for start in range(0, len(imgs), batch_size):
        xb = imgs[start : start + batch_size].to(device, non_blocking=True)
        t_out = net.normalization(net.teacher(xb))
        s_out = net.student(xb)
        ae_out = net.autoencoder(xb)

        s_first = s_out[:, :384]
        s_second = s_out[:, 384:]
        m_loc = torch.mean((t_out - s_first) ** 2, dim=1)
        m_glob = torch.mean((ae_out - s_second) ** 2, dim=1)

        loc_list.append(m_loc.cpu())
        glob_list.append(m_glob.cpu())
        feat_list.append(s_first.half().cpu())

    return (
        torch.cat(loc_list, dim=0),
        torch.cat(glob_list, dim=0),
        torch.cat(feat_list, dim=0),
    )


def evaluate_category(
    cat: str,
    data_root: Path,
    models_dir: Path,
    size: str,
    K: int,
    T: float,
    w: float,
    mode: str,
    device: str,
) -> dict[str, dict[str, float]]:
    from puad.dataset import build_dataset
    from puad.efficientad.inference import load_efficient_ad

    cat_dir = data_root / cat
    train_ds, val_ds, test_ds = build_dataset(str(cat_dir))
    n_train, n_val, n_test = len(train_ds), len(val_ds), len(test_ds)

    tr_imgs = torch.stack([train_ds[i] for i in range(n_train)], dim=0)
    va_imgs = torch.stack([val_ds[i] for i in range(n_val)], dim=0)
    te_imgs = torch.stack([test_ds[i][0] for i in range(n_test)], dim=0)

    test_rel_paths = [Path(p).relative_to(cat_dir).as_posix() for p, _ in test_ds.samples]
    y_test = np.array(
        [["good", "logical_anomalies", "structural_anomalies"].index(p.split("/")[1]) for p in test_rel_paths]
    )

    net = load_efficient_ad(str(models_dir), size.lower(), "mvtec_loco_anomaly_detection", cat)
    all_imgs = torch.cat([tr_imgs, va_imgs, te_imgs], dim=0)
    loc_all, glob_all, feat_all = extract_single_pass(net, all_imgs, device=device)

    # Split strictly by train / val / test
    loc_val, loc_test = loc_all[n_train : n_train + n_val].to(device), loc_all[n_train + n_val :].to(device)
    glob_val, glob_test = glob_all[n_train : n_train + n_val].to(device), glob_all[n_train + n_val :].to(device)

    # 1. Global-mean Mahalanobis (PUAD global branch)
    gap_all = feat_all.float().mean(dim=(2, 3)).numpy()
    s_glob_all, _, _ = mahalanobis_ledoit_wolf(gap_all[:n_train], gap_all[n_train:])
    s_glob_val, s_glob_test = s_glob_all[:n_val], s_glob_all[n_val:]

    # 2. QCS (native 56x56 normalization + contrast score)
    qcs = QuantileContrastScorer().fit(loc_val, glob_val)
    m56_val = qcs.fuse_native(loc_val, glob_val)
    m56_test = qcs.fuse_native(loc_test, glob_test)

    s_max56_val = m56_val.flatten(1).max(dim=1).values.cpu().numpy()
    s_max56_test = m56_test.flatten(1).max(dim=1).values.cpu().numpy()

    s_qcs_val = qcs.score(loc_val, glob_val)[0].cpu().numpy()
    s_qcs_test = qcs.score(loc_test, glob_test)[0].cpu().numpy()

    # 3. SSPP (spherical soft-prototype proportion)
    sspp = SphericalSoftPrototypeProportion(num_prototypes=K, temperature=T, mode=mode)
    sspp.fit(feat_all[:n_train].to(device))
    s_sspp_val = sspp.score(feat_all[n_train : n_train + n_val].to(device))
    s_sspp_test = sspp.score(feat_all[n_train + n_val :].to(device))

    # 4. Validation-only z-score calibration & fusion
    cal_max = ValidationCalibrator(weight=w)
    cal_max.fit_branch("e", s_max56_val).fit_branch("g", s_glob_val)
    puad_max56_test = cal_max.transform("e", s_max56_test) + cal_max.transform("g", s_glob_test)

    cal_qcs = ValidationCalibrator(weight=w)
    cal_qcs.fit_branch("e", s_qcs_val).fit_branch("g", s_glob_val)
    puad_qcs_val = cal_qcs.transform("e", s_qcs_val) + cal_qcs.transform("g", s_glob_val)
    puad_qcs_test = cal_qcs.transform("e", s_qcs_test) + cal_qcs.transform("g", s_glob_test)

    sopro_test = ValidationCalibrator(weight=w).fuse(puad_qcs_val, puad_qcs_test, s_sspp_val, s_sspp_test)

    return {
        "PUAD_56x56_norm": compute_metrics(y_test, puad_max56_test),
        "PUAD_plus_QCS": compute_metrics(y_test, puad_qcs_test),
        "SSPP_only": compute_metrics(y_test, s_sspp_test),
        "SoPro_AD": compute_metrics(y_test, sopro_test),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate SoPro-AD on MVTec LOCO AD")
    parser.add_argument("--data-root", type=Path, required=True, help="Path to MVTec LOCO AD dataset directory")
    parser.add_argument("--models-dir", type=Path, required=True, help="Path to official EfficientAD/PUAD checkpoints")
    parser.add_argument("--puad-repo", type=Path, required=True, help="Path to cloned PUAD repository")
    parser.add_argument("--size", type=str, default="m", choices=["m", "s"], help="EfficientAD backbone size")
    parser.add_argument("--K", type=int, default=32, help="Number of spherical prototypes")
    parser.add_argument("--T", type=float, default=30.0, help="Soft assignment temperature")
    parser.add_argument("--w", type=float, default=0.20, help="Fixed SSPP fusion weight")
    parser.add_argument("--mode", type=str, default="direction", choices=["direction", "norm", "fg_gated"])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    sys.path.insert(0, str(args.puad_repo))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    all_results = {}
    for cat in CATEGORIES:
        res = evaluate_category(
            cat=cat,
            data_root=args.data_root,
            models_dir=args.models_dir,
            size=args.size,
            K=args.K,
            T=args.T,
            w=args.w,
            mode=args.mode,
            device=args.device,
        )
        all_results[cat] = res
        r = res["SoPro_AD"]
        print(f"[{cat:20s}] SoPro-AD | LA={r['LA']:.2f}%  SA={r['SA']:.2f}%  Mean={r['Mean']:.2f}%", flush=True)

    macro = {}
    for variant in all_results[CATEGORIES[0]]:
        macro[variant] = {
            m: float(np.mean([all_results[c][variant][m] for c in CATEGORIES]))
            for m in ("LA", "SA", "Mean", "Overall")
        }
    all_results["macro_mean"] = macro

    print("\n=== Macro Mean (MVTec LOCO AD) ===")
    for variant, m in macro.items():
        print(f"  {variant:18s} | LA={m['LA']:.2f}%  SA={m['SA']:.2f}%  Mean={m['Mean']:.2f}%  Overall={m['Overall']:.2f}%")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.output_dir / f"sopro_ad_{args.mode}_K{args.K}_T{int(args.T)}_w{args.w:.2f}.json"
    out_json.write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    out_csv = args.output_dir / f"sopro_ad_{args.mode}_K{args.K}_T{int(args.T)}_w{args.w:.2f}.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "variant", "LA", "SA", "Mean", "Overall"])
        for cat in CATEGORIES + ["macro_mean"]:
            for variant, m in all_results[cat].items():
                writer.writerow([cat, variant, f"{m['LA']:.4f}", f"{m['SA']:.4f}", f"{m['Mean']:.4f}", f"{m['Overall']:.4f}"])
    print(f"\nSaved results to {out_json} and {out_csv}")


if __name__ == "__main__":
    main()
