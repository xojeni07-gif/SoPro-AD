"""Core modules of SoPro-AD:
  - QuantileContrastScorer (QCS): Native 56x56 quantile normalization, branch fusion,
    and peak-minus-baseline contrast scoring (Eqs. 1-2).
  - SphericalSoftPrototypeProportion (SSPP): Spherical K-means++ on L2-normalized local
    features, soft proportion pooling, and Ledoit-Wolf shrinkage Mahalanobis scoring (Eqs. 3-4).
  - ValidationCalibrator: Validation-only z-score standardization and score fusion (Eq. 5).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.covariance import LedoitWolf


@torch.no_grad()
def spherical_kmeans(
    features: torch.Tensor,
    num_prototypes: int = 32,
    n_init: int = 6,
    max_iter: int = 40,
    seed: int = 0,
) -> torch.Tensor:
    """Deterministic spherical K-means++ on L2-normalized descriptors [M, D].

    Args:
        features: Unit-norm feature matrix of shape (M, D) on CPU or CUDA.
        num_prototypes: Number of unit direction prototypes K.
        n_init: Number of random K-means++ restarts.
        max_iter: Maximum Lloyd iterations per restart.
        seed: Base random seed.

    Returns:
        Unit-norm prototype matrix of shape (K, D).
    """
    X = F.normalize(features.float(), dim=-1)
    M, D = X.shape
    best_centroids = None
    best_inertia = float("inf")

    for init_idx in range(n_init):
        g = torch.Generator(device=X.device)
        g.manual_seed(seed + 1009 * init_idx + 37 * num_prototypes)

        centroids = torch.empty((num_prototypes, D), dtype=X.dtype, device=X.device)
        first = torch.randint(0, M, (1,), generator=g, device=X.device).item()
        centroids[0] = X[first]
        min_dist = (1.0 - (X @ centroids[0])).clamp_min_(0.0)

        for c in range(1, num_prototypes):
            probs = min_dist + 1e-12
            probs = probs / probs.sum()
            chosen = torch.multinomial(probs, 1, generator=g).item()
            centroids[c] = X[chosen]
            if c + 1 < num_prototypes:
                dist_new = (1.0 - (X @ centroids[c])).clamp_min_(0.0)
                min_dist = torch.minimum(min_dist, dist_new)

        for _ in range(max_iter):
            sims = X @ centroids.T
            assign = sims.argmax(dim=1)
            new_centroids = torch.zeros_like(centroids)
            new_centroids.index_add_(0, assign, X)
            counts = torch.bincount(assign, minlength=num_prototypes)
            empty = counts == 0
            if empty.any():
                rand_fill = torch.randint(
                    0, M, (int(empty.sum().item()),), generator=g, device=X.device
                )
                new_centroids[empty] = X[rand_fill]
            new_centroids = F.normalize(new_centroids, dim=-1)
            shift = (centroids - new_centroids).norm(dim=-1).max().item()
            centroids = new_centroids
            if shift < 1e-5:
                break

        sims = X @ centroids.T
        inertia = float((1.0 - sims.max(dim=1).values).sum().item())
        if inertia < best_inertia:
            best_inertia = inertia
            best_centroids = centroids.clone()

    return best_centroids


def mahalanobis_ledoit_wolf(
    train_vectors: np.ndarray,
    eval_vectors: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit Ledoit-Wolf shrinkage covariance strictly on train_vectors and return
    unsquared Mahalanobis distances on eval_vectors along with (mean, precision)."""
    tr64 = np.asarray(train_vectors, dtype=np.float64)
    ev64 = np.asarray(eval_vectors, dtype=np.float64)

    est = LedoitWolf(store_precision=False)
    est.fit(tr64)
    cov = est.covariance_
    vals, vecs = np.linalg.eigh(cov)
    cutoff = max(float(vals.max()) * 1e-10, 1e-12)
    keep = vals > cutoff

    precision = (vecs[:, keep] / vals[keep]) @ vecs[:, keep].T
    diff = ev64 - est.location_
    proj = diff @ vecs[:, keep]
    dist = np.sqrt(np.sum((proj ** 2) / vals[keep], axis=1))
    return dist, est.location_, precision


@dataclass
class QuantileStats:
    qa_loc: float
    qb_loc: float
    qa_glob: float
    qb_glob: float


class QuantileContrastScorer:
    """Native-resolution Quantile-Contrast Scoring (QCS, Eqs. 1-2)."""

    def __init__(self, q_low: float = 0.90, q_high: float = 0.995, peak_q: float = 0.999, base_q: float = 0.50):
        self.q_low = q_low
        self.q_high = q_high
        self.peak_q = peak_q
        self.base_q = base_q
        self.stats: Optional[QuantileStats] = None

    @torch.no_grad()
    def fit(self, val_loc_maps: torch.Tensor, val_glob_maps: torch.Tensor) -> "QuantileContrastScorer":
        """Estimate pooled (0.90, 0.995) quantiles strictly on normal validation maps [N_val, H, W]."""
        ql = torch.tensor([self.q_low, self.q_high], device=val_loc_maps.device, dtype=val_loc_maps.dtype)
        qa_loc, qb_loc = torch.quantile(val_loc_maps.reshape(-1), ql).tolist()
        qa_glob, qb_glob = torch.quantile(val_glob_maps.reshape(-1), ql).tolist()
        self.stats = QuantileStats(qa_loc=qa_loc, qb_loc=qb_loc, qa_glob=qa_glob, qb_glob=qb_glob)
        return self

    @torch.no_grad()
    def fuse_native(self, loc_maps: torch.Tensor, glob_maps: torch.Tensor) -> torch.Tensor:
        """Compute native 56x56 fused error map M_56 (Eq. 1)."""
        assert self.stats is not None, "Call fit() on normal validation maps before scoring."
        s = self.stats
        m_loc = 0.1 * (loc_maps - s.qa_loc) / (s.qb_loc - s.qa_loc)
        m_glob = 0.1 * (glob_maps - s.qa_glob) / (s.qb_glob - s.qa_glob)
        return 0.5 * (m_loc + m_glob)

    @torch.no_grad()
    def score(
        self,
        loc_maps: torch.Tensor,
        glob_maps: torch.Tensor,
        return_pixel_map: bool = False,
        out_size: Tuple[int, int] = (256, 256),
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Compute image-level QCS score s_QCS = q_0.999(M_56) - q_0.50(M_56) (Eq. 2).
        Bilinear upsampling is deferred and executed only when return_pixel_map=True.
        """
        m56 = self.fuse_native(loc_maps, glob_maps)
        flat = m56.flatten(1)
        s_qcs = torch.quantile(flat, self.peak_q, dim=1) - torch.quantile(flat, self.base_q, dim=1)
        pixel_map = None
        if return_pixel_map:
            pixel_map = F.interpolate(m56.unsqueeze(1), size=out_size, mode="bilinear", align_corners=False).squeeze(1)
        return s_qcs, pixel_map


class SphericalSoftPrototypeProportion:
    """Spherical Soft-Prototype Proportion (SSPP, Eqs. 3-4).

    Supports:
      - mode="direction": pure unit-sphere soft proportions (default SoPro-AD)
      - mode="norm": L2-norm-weighted prototype mass (ablation)
      - mode="fg_gated": top-25% foreground-deviation-gated prototype mass (ablation)
    """

    def __init__(
        self,
        num_prototypes: int = 32,
        temperature: float = 30.0,
        mode: str = "direction",
        n_init: int = 6,
        max_iter: int = 40,
        seed: int = 0,
    ):
        assert mode in ("direction", "norm", "fg_gated"), f"Unsupported mode: {mode}"
        self.num_prototypes = num_prototypes
        self.temperature = temperature
        self.mode = mode
        self.n_init = n_init
        self.max_iter = max_iter
        self.seed = seed

        self.centroids: Optional[torch.Tensor] = None
        self.mu_pix: Optional[torch.Tensor] = None
        self.tau_fg: Optional[float] = None
        self.mu_p: Optional[np.ndarray] = None
        self.precision_p: Optional[np.ndarray] = None

    @torch.no_grad()
    def _pool_batch(self, student_feat: torch.Tensor) -> torch.Tensor:
        """Convert [B, C, H, W] Student features into [B, K] prototype proportion vectors (Eq. 3)."""
        assert self.centroids is not None
        sp = student_feat.flatten(2).permute(0, 2, 1).contiguous().float()  # [B, N, C]
        norms = sp.norm(dim=-1, keepdim=True)
        unit_f = sp / (norms + 1e-12)
        sims = torch.einsum("bnc,kc->bnk", unit_f, self.centroids)
        assign = torch.softmax(self.temperature * sims, dim=-1)

        if self.mode == "direction":
            return assign.mean(dim=1)
        if self.mode == "norm":
            return (assign * norms).mean(dim=1)
        # mode == "fg_gated"
        assert self.mu_pix is not None and self.tau_fg is not None
        dev = (sp - self.mu_pix).norm(dim=-1, keepdim=True)
        gate = (dev >= self.tau_fg).float()
        return (assign * gate).mean(dim=1)

    @torch.no_grad()
    def fit(self, train_student_feats: torch.Tensor, batch_size: int = 32) -> "SphericalSoftPrototypeProportion":
        """Fit spherical K-means++ prototypes and Ledoit-Wolf shrinkage covariance on normal training maps."""
        device = train_student_feats.device
        N_tr = train_student_feats.shape[0]

        # Subsample 2x2 strided pixels for fast, deterministic prototype fitting
        sub = train_student_feats[:, :, ::2, ::2].permute(0, 2, 3, 1).reshape(-1, train_student_feats.shape[1]).float()
        self.centroids = spherical_kmeans(
            sub,
            num_prototypes=self.num_prototypes,
            n_init=self.n_init,
            max_iter=self.max_iter,
            seed=self.seed,
        ).to(device)

        if self.mode == "fg_gated":
            self.mu_pix = train_student_feats.float().mean(dim=(0, 2, 3)).to(device)
            dev_tr = (sub - self.mu_pix).norm(dim=-1)
            self.tau_fg = float(torch.quantile(dev_tr, 0.75).item())

        props = []
        for start in range(0, N_tr, batch_size):
            batch = train_student_feats[start : start + batch_size]
            props.append(self._pool_batch(batch).cpu().numpy())
        P_train = np.concatenate(props, axis=0)

        _, self.mu_p, self.precision_p = mahalanobis_ledoit_wolf(P_train, P_train)
        return self

    @torch.no_grad()
    def score(self, student_feats: torch.Tensor, batch_size: int = 32) -> np.ndarray:
        """Compute SSPP Mahalanobis anomaly scores s_SSPP (Eq. 4)."""
        assert self.mu_p is not None and self.precision_p is not None
        props = []
        for start in range(0, student_feats.shape[0], batch_size):
            props.append(self._pool_batch(student_feats[start : start + batch_size]).cpu().numpy())
        P = np.concatenate(props, axis=0).astype(np.float64)
        diff = P - self.mu_p
        quad = np.einsum("bi,ij,bj->b", diff, self.precision_p, diff)
        return np.sqrt(np.maximum(quad, 0.0))


class ValidationCalibrator:
    """Validation-only z-score standardization and fixed-weight fusion (Eq. 5)."""

    def __init__(self, weight: float = 0.20):
        self.weight = weight
        self.stats: dict[str, Tuple[float, float]] = {}

    def fit_branch(self, name: str, val_scores: np.ndarray) -> "ValidationCalibrator":
        arr = np.asarray(val_scores, dtype=np.float64)
        mu = float(arr.mean())
        sd = float(arr.std(ddof=0))
        assert sd > 0 and np.isfinite(mu) and np.isfinite(sd), f"Invalid validation stats for {name}"
        self.stats[name] = (mu, sd)
        return self

    def transform(self, name: str, scores: np.ndarray) -> np.ndarray:
        mu, sd = self.stats[name]
        return (np.asarray(scores, dtype=np.float64) - mu) / sd

    def fuse(self, base_val: np.ndarray, base_eval: np.ndarray, sspp_val: np.ndarray, sspp_eval: np.ndarray) -> np.ndarray:
        self.fit_branch("base", base_val)
        self.fit_branch("sspp", sspp_val)
        return self.transform("base", base_eval) + self.weight * self.transform("sspp", sspp_eval)
