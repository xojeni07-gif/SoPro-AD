"""Measure overhead of QCS and SSPP scoring modules at B=1 FP16."""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F


@torch.inference_mode()
def time_fn(fn, warmup: int = 50, iters: int = 300, is_cuda: bool = True) -> float:
    for _ in range(warmup):
        fn()
    if is_cuda:
        torch.cuda.synchronize()
    times = []
    for _ in range(5):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        if is_cuda:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000.0 / iters)
    return float(np.median(times))


def main():
    parser = argparse.ArgumentParser(description="Benchmark QCS + SSPP plug-in latency overhead")
    parser.add_argument("--K", type=int, default=32)
    parser.add_argument("--T", type=float, default=30.0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    is_cuda = device.type == "cuda"
    dtype = torch.float16 if is_cuda else torch.float32

    m_loc = torch.randn(1, 56, 56, device=device, dtype=dtype)
    m_glob = torch.randn(1, 56, 56, device=device, dtype=dtype)
    student = torch.randn(1, 384, 56, 56, device=device, dtype=dtype)
    centroids = F.normalize(torch.randn(args.K, 384, device=device, dtype=dtype), dim=-1)
    mu_p = torch.zeros(args.K, device=device, dtype=torch.float32)
    prec_p = torch.eye(args.K, device=device, dtype=torch.float32)

    def orig_post():
        loc_up = F.interpolate(m_loc.unsqueeze(1), size=(256, 256), mode="bilinear", align_corners=False)
        glob_up = F.interpolate(m_glob.unsqueeze(1), size=(256, 256), mode="bilinear", align_corners=False)
        return (0.5 * (loc_up * 0.1 + glob_up * 0.1)).max()

    def qcs_post():
        m56 = 0.5 * (m_loc * 0.1 + m_glob * 0.1)
        flat = m56.float().flatten(1)
        return torch.quantile(flat, 0.999, dim=1) - torch.quantile(flat, 0.50, dim=1)

    def sspp_head():
        sp = student.flatten(2).transpose(1, 2)  # [1, 3136, 384]
        unit_f = F.normalize(sp, dim=-1)
        p = torch.softmax((unit_f @ centroids.T) * args.T, dim=-1).mean(dim=1).float()
        diff = p - mu_p
        return torch.sqrt(torch.clamp((diff @ prec_p * diff).sum(dim=-1), min=0.0))

    t_orig = time_fn(orig_post, is_cuda=is_cuda)
    t_qcs = time_fn(qcs_post, is_cuda=is_cuda)
    t_sspp = time_fn(sspp_head, is_cuda=is_cuda)
    print(f"Device: {device} | dtype: {dtype}")
    print(f"  256x256 orig post-processing : {t_orig:.4f} ms")
    print(f"  56x56 QCS post-processing    : {t_qcs:.4f} ms")
    print(f"  SSPP (K={args.K}, T={args.T:g}) head      : {t_sspp:.4f} ms")
    print(f"  Net delta (QCS + SSPP - orig): {(t_qcs + t_sspp - t_orig):+.4f} ms")


if __name__ == "__main__":
    main()
