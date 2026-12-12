"""
xwarp.py - XWARP: Cross-network Wasserstein-Anchored Region Prototypes.
Transferring a multi-granularity traffic forecaster (MGFGCN) to road networks it was never trained on.

ONE FILE, everything included: data loading and splits (identical to the official MGFGCN pipeline),
the MGFGCN spatio-temporal blocks (same equations as the official code), the new method, the
baselines (including the retraining route proposed by the MGFGCN authors), the leave-one-network-out
protocol, a results summary and a synthetic self-test.

---------------------------------------------------------------------------------------------------
THE GAP (stated by the MGFGCN authors, Pattern Recognition 183 (2027) 115043, Conclusion)
  "Deployment in a new city requires reconstructing the region-level graph and retraining or
   fine-tuning the node-specific parameters, as the current model does not support direct zero-shot
   transfer. Future work will investigate more transferable graph representations."
Three properties of MGFGCN block transfer:
  G1  Regions are rebuilt per network by spectral clustering, so region k has no shared meaning across
      networks and the region-level parameters cannot be reused.
  G2  Every node-specific parameter (spatial node factors, additive node embeddings, layer-specific
      temporal node factors) is a free table indexed by sensor identity.
  G3  Time-slot embeddings are indexed by (sample index mod N_t) from the first day of each series,
      and the PeMS series start on different weekdays (PEMS03 Sat, PEMS04 Mon, PEMS07 Mon, PEMS08 Fri),
      so slot k means a different weekday in each network.

THE METHOD (XWARP)
  C1  Shared Wasserstein region prototypes. Every sensor is described by the quantile functions of its
      time-of-day traffic distribution (WHEN) and of its scale-free flow-value distribution (HOW MUCH).
      In 1-D, W2 is the L2 distance between quantile functions and the W2 barycentre is their mean, so
      K-means on pooled source sensors gives prototypes that are Wasserstein barycentres and mean the same
      thing in every network. Any sensor of any network is softly assigned to them from its history.
      The region branch is indexed by prototype, so it transfers unchanged.
  C2  Prototype-mixture node parameters. Instead of a table per sensor, each node parameter is a convex
      mixture of PROTOTYPE parameter vectors (theta_i = sum_k S_ik Theta_k) plus a small residual generated
      from the sensor's fingerprint by a hyper-network. The mixture gives every new sensor a structured,
      interpretable starting point; the residual adds sensor-level detail.
  C3  Calendar-aligned time slots (Monday 00:00 = slot 0 in every network), so the shared time-of-week
      embeddings have the same meaning across networks.
  C4  History-length augmentation. During pre-training, source fingerprints and assignments are
      re-computed from random 1-, 3- and 7-day windows, so the model is trained on the same kind of
      short-history descriptors it will see on a new network.
  C5  Anchored few-shot adaptation. When D days of target data are available, all weights are
      fine-tuned with an L2-SP penalty towards the pre-trained weights (prevents forgetting with
      little data); with fewer than min_val_windows validation windows, a fixed epoch budget is used
      instead of selecting epochs on a tiny hold-out.

PROTOCOL: leave-one-network-out over PEMS03/04/07/08. For a target network only the D days before its
test segment (D in {1, 3, 7}) are used. Test = official test segment (last 20%).
  zeroshot  pre-trained XWARP, no gradient step on the target
  fewshot   pre-trained model fine-tuned on the D days
  scratch   MGFGCN trained on the D days only
  transfer  the authors' route: MGFGCN pre-trained on the sources (own tables and spectral regions per
            network), new target tables and spectral regions, fine-tuned on the D days
  full      MGFGCN on the full target training segment (upper bound)
  ha, last  historical average (time-of-week, from the D days) and last value

VARIANTS (ablations)
  xwarp         C1-C5
  xwarp_spec    per-network spectral regions instead of shared prototypes      (tests C1)
  xwarp_nomix   node parameters from the hyper-network only                    (tests C2)
  xwarp_nohyper node parameters from the prototype mixture only                (tests C2)
  xwarp_nocal   official slot index instead of calendar alignment              (tests C3)
  xwarp_noaug   fingerprints from the full training segment only               (tests C4)
  xwarp_noreg   no region branch                                               (region granularity)
  -- added in v1.4 (isolate what the shared Wasserstein prototypes contribute) --
  xwarp_local   same descriptors, K-means fitted on each network's own history (NOT shared)  (sharing)
  xwarp_rand    K random source sensors as prototypes instead of barycentres               (barycentres)
  xwarp_tonly   prototypes from timing quantiles only                                      (timing info)
  xwarp_vonly   prototypes from value quantiles only (closest to MGFGCN's W1 regions)      (value info)
  xwarp_fonly   generator sees the fingerprint f only, not the prototype weights S;
                compare with xwarp_nomix (generator sees [f, S])                           (C1 feeds C2)
  -- added in v1.5 --
  xwarp_pool1   region states pooled once from the input, as in MGFGCN (no layer-wise re-pooling)
  xwarp_nogate  region branch broadcast without the node gate
  xwarp_p95sen  value quantiles scaled by each sensor's own P95 instead of the network P95
  xwarp_p95src  value quantiles scaled by a fixed P95 taken from the source networks
  xwarp_shift   timing quantiles measured from 04:00 instead of 00:00 (midnight-boundary test)
  mgfgcn        transductive MGFGCN (tables + official spectral regions), used by scratch/transfer/full

DATA: data/<NAME>/<NAME>.npz with key 'data' (L, N, C) - the raw files MGFGCN uses.

RUN (PyCharm "Parameters" box):
  (empty)  = the whole plan, in order: selftest (stops if it fails) -> dast -> loo with
             xwarp, xwarp_nomix, xwarp_noreg, xwarp_spec and scratch/transfer/zeroshot/fewshot -> summary
             Re-running after a stop continues where it left off (finished results are skipped).
  selftest                                  synthetic smoke test, ~3 min on CPU (run this first)
  dast                                      DASTNet protocol (PEMS04/07/08, other two as sources, 10 target
                                            days, 15/30/60-min horizons), seeds 0-2, xwarp + xwarp_nomix
  loo --variants xwarp xwarp_nomix xwarp_noreg xwarp_spec      four-network leave-one-network-out
  loo --targets PEMS08 --seeds 0            one target, all variants and baselines
  summary
  analyze                                   no training: prototype-bank stability across networks (Hungarian
                                            matching), target distance to the prototypes, and a permutation
                                            test of Proposition 2 on a saved checkpoint -> analysis.md
  v1.5 options: --K 8|16|32|48 (prototype count; use a separate --save_dir per K), fractional --days
  (e.g. 0.25 0.5 1 3 7 10), and `summary` now also writes summary_seeds.md (per-seed results, 95% CIs,
  paired differences and, for runs made with v1.5, day-level paired bootstrap CIs).
  v1.4 ablations on the single-source pairs (after the current plan has finished):
  loo --targets PEMS03 PEMS08 --sources PEMS03 PEMS08 --save_dir ./save_xwarp
      --variants xwarp_local xwarp_rand xwarp_tonly xwarp_vonly xwarp_fonly --protocols zeroshot fewshot
FOLDERS (v1.2): with 3 or more networks the default --save_dir is ./save_xwarp_multi, so the finished
single-source results in ./save_xwarp are never touched. Pre-training and transfer results are redone
automatically if the set of source networks changes.
Results: <save_dir>/<TARGET>/res_<protocol>_<variant>_D<d>_s<seed>.json (leave-one-network-out),
         <save_dir>/<TARGET>/dres_<protocol>_<variant>_D10_s<seed>.json (DASTNet protocol),
         summary.md and summary_dast.md
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CODE_VERSION = "xwarp-1.5"
SPD, SPW = 288, 2016
START_DOW = {"PEMS03": 5, "PEMS04": 0, "PEMS07": 0, "PEMS08": 4}   # Monday = 0 (verified start dates)
NETWORKS = ["PEMS03", "PEMS04", "PEMS07", "PEMS08"]

CFG = dict(
    # MGFGCN backbone (PEMS08 configuration of the paper; N_t = 2016 reproduces its 0.788 M parameters)
    T=12, Q=12, hid=48, layers=5, drop=0.2, K=24, N_t=SPW,
    sdim_node=[10, 10, 12], sdim_region=[10, 5, 12], tdim_node=[10, 10, 12, 24], tdim_region=[10, 5, 12, 24],
    lr=1e-3, wd=1e-4, clip=5.0,
    # descriptors and prototypes
    n_quant=32, proto_tau=0.5, prior_smooth=0.1,
    # node-parameter generator
    desc_hidden=64, desc_emb=32, hyper_scale=0.1, emb_noise=0.05,
    # history-length augmentation
    aug_days=(1, 3, 7), aug_bank=6, aug_prob=0.5,
    # pre-training (fixed budget, best source-validation epoch kept)
    pre_epochs=100, iters=400, val_cap=512,
    # few-shot fine-tuning
    ft_lr=3e-4, ft_epochs=60, ft_patience=10, ft_small_epochs=15, l2sp=1e-3,
    # MGFGCN trained on D days
    sc_epochs=200, sc_patience=20, sc_small_epochs=60,
    # full-data MGFGCN (official schedule)
    full_epochs=300, full_patience=30, milestones=[100, 150, 200, 220, 240, 260, 280], gamma=0.9,
    min_val_windows=100, days=(1, 3, 7), seeds=(0, 1, 2), full_seeds=(0,),
    # DASTNet protocol (Tang et al., CIKM 2022): other two of PEMS04/07/08 as sources, ten consecutive days
    # drawn at random from the target's training segment, official validation and test segments
    dast_days=10, dast_targets=("PEMS04", "PEMS07", "PEMS08"), dast_variants=("xwarp", "xwarp_nomix"),
)
# DASTNet's published results, Table 1 of the paper (mean over 5 runs): (MAE, RMSE, MAPE %) at 15/30/60 min
DASTNET_PUBLISHED = {
    "PEMS04": [(19.25, 28.91, 13.30), (20.67, 30.78, 14.56), (22.82, 33.77, 16.10)],
    "PEMS07": [(20.91, 31.85, 8.95), (22.96, 34.80, 9.87), (26.88, 40.12, 11.75)],
    "PEMS08": [(15.26, 22.70, 9.64), (16.41, 24.57, 10.46), (18.84, 28.06, 11.72)],
}
DAST_STEPS = (3, 6, 12)   # 15, 30 and 60 minutes
VARIANTS = {   # region mode, node-parameter mode, calendar, augmentation, region branch, gate
    "xwarp":         dict(regions="proto", node="mix+hyper", cal=True, aug=True, region=True),
    "xwarp_spec":    dict(regions="spec", node="mix+hyper", cal=True, aug=True, region=True),
    "xwarp_nomix":   dict(regions="proto", node="hyper", cal=True, aug=True, region=True),
    "xwarp_nohyper": dict(regions="proto", node="mix", cal=True, aug=True, region=True),
    "xwarp_nocal":   dict(regions="proto", node="mix+hyper", cal=False, aug=True, region=True),
    "xwarp_noaug":   dict(regions="proto", node="mix+hyper", cal=True, aug=False, region=True),
    "xwarp_noreg":   dict(regions="proto", node="mix+hyper", cal=True, aug=True, region=False),
    # v1.4 ablations of C1 (desc = which quantile block defines the prototypes; genS = generator sees S)
    "xwarp_local":   dict(regions="local", node="mix+hyper", cal=True, aug=True, region=True),
    "xwarp_rand":    dict(regions="rand", node="mix+hyper", cal=True, aug=True, region=True),
    "xwarp_tonly":   dict(regions="proto", node="mix+hyper", cal=True, aug=True, region=True, desc="time"),
    "xwarp_vonly":   dict(regions="proto", node="mix+hyper", cal=True, aug=True, region=True, desc="value"),
    "xwarp_fonly":   dict(regions="proto", node="hyper", cal=True, aug=True, region=True, genS=False),
    # v1.5 ablations (repool / gate = region-branch mechanics; scale / origin = descriptor choices)
    "xwarp_pool1":   dict(regions="proto", node="mix+hyper", cal=True, aug=True, region=True, repool=False),
    "xwarp_nogate":  dict(regions="proto", node="mix+hyper", cal=True, aug=True, region=True, gate=False),
    "xwarp_p95sen":  dict(regions="proto", node="mix+hyper", cal=True, aug=True, region=True, scale="sensor"),
    "xwarp_p95src":  dict(regions="proto", node="mix+hyper", cal=True, aug=True, region=True, scale="source"),
    "xwarp_shift":   dict(regions="proto", node="mix+hyper", cal=True, aug=True, region=True, origin=48),
    "mgfgcn":        dict(regions="official", node="table", cal=True, aug=False, region=True),
}
PROTOCOLS = ("ha", "last", "scratch", "full", "transfer", "zeroshot", "fewshot")


# =================================================================================================
# Data
# =================================================================================================
class Net:
    """One road network with the official 60/20/20 split (int(), as in pre_process_data.py)."""

    def __init__(self, name, series, dow0):
        self.name, self.X = name, np.asarray(series, np.float32)
        self.L, self.N = self.X.shape
        self.dow0 = dow0
        self.tr, self.va = int(self.L * 0.6), int(self.L * 0.8)
        self.bs = 32 if self.N <= 200 else 16                     # paper: 32 on PEMS08, 16 otherwise

    def starts(self, a, b):
        """Window starts fully inside [a, b): 12 inputs + 12 targets (official generate_seq)."""
        return np.arange(a, b - 23) if b - a >= 24 else np.zeros(0, dtype=np.int64)

    def slots(self, starts, calendar=True):
        """Time-of-week slot of each window's first input step. calendar=False = official index."""
        return ((self.dow0 * SPD if calendar else 0) + np.asarray(starts)) % SPW

    def warm(self, days):
        return max(0, self.va - int(round(days * SPD))), self.va


def load_net(name, root):
    for p in (Path(root) / name / f"{name}.npz", Path(root) / f"{name}.npz"):
        if p.exists():
            d = np.load(p)
            arr = d["data"] if "data" in d.files else d[d.files[0]]
            return Net(name, arr[..., 0] if arr.ndim == 3 else arr, START_DOW.get(name, 0))
    raise FileNotFoundError(f"{name}: expected {Path(root) / name / (name + '.npz')}")


# =================================================================================================
# Sensor descriptors, W1 distances, shared Wasserstein prototypes
# =================================================================================================
def _quantiles_from_mass(mass, M):
    mass = mass + 1e-6
    cdf = np.cumsum(mass / mass.sum(1, keepdims=True), 1)
    u = (np.arange(M) + 0.5) / M
    edges = np.arange(1, mass.shape[1] + 1) / mass.shape[1]
    return np.stack([np.interp(u, np.concatenate([[0.0], c]), np.concatenate([[0.0], edges])) for c in cdf])


def describe(net, a, b, M, scale="network", p95ref=None, origin=0):
    """Descriptors of every sensor from history [a, b): (features, q_time, q_value).
    scale: 'network' (P95 of all positive flows of the network in the window, default), 'sensor' (each
    sensor's own P95) or 'source' (fixed p95ref from the source networks). origin: slot at which the day
    starts for the timing quantiles (0 = midnight)."""
    seg = net.X[a:b].astype(np.float64)
    N = seg.shape[1]
    tod = (a + np.arange(len(seg))) % SPD                          # PeMS series start at 00:00
    m = seg > 0
    s = np.zeros((SPD, N)); c = np.zeros((SPD, N))
    np.add.at(s, tod, seg * m); np.add.at(c, tod, m)
    prof = np.where(c > 0, s / np.maximum(c, 1), np.nan).T
    for i in range(N):
        ok = ~np.isnan(prof[i])
        if ok.all():
            continue
        if not ok.any():
            prof[i] = 1.0; continue
        x = np.arange(SPD); xo = x[ok]
        prof[i] = np.interp(x, np.concatenate([xo - SPD, xo, xo + SPD]), np.tile(prof[i, ok], 3))
    prof = np.maximum(prof, 0.0)
    qT = _quantiles_from_mass(np.roll(prof, -origin, axis=1) if origin else prof, M)   # WHEN
    p95 = np.percentile(seg[m], 95) if m.any() else 1.0
    if scale == "source" and p95ref is not None:
        p95 = float(p95ref)
    if scale == "sensor":
        p95 = np.array([np.percentile(seg[m[:, i], i], 95) if m[:, i].any() else 1.0 for i in range(N)]) + 1e-6
    else:
        p95 = np.full(N, p95)
    u = (np.arange(M) + 0.5) / M
    qV = np.stack([np.quantile(seg[m[:, i], i], u) / p95[i] if m[:, i].any() else np.zeros(M) for i in range(N)])  # HOW MUCH
    mean = prof.mean(1)
    ang = prof.argmax(1) / SPD * 2 * np.pi
    extra = np.stack([np.log((mean + 1.0) / p95), prof.std(1) / (mean + 1e-6), np.sin(ang), np.cos(ang),
                      1.0 - m.mean(0)], 1)
    return np.concatenate([qT, qV, extra], 1).astype(np.float32), qT, qV


def fast_w1(seg):
    """Exact pairwise W1 between the value distributions of the columns (equal sample sizes),
    identical to the official scipy loop in pre_process_data.py."""
    s = np.sort(seg.astype(np.float64), 0)
    N = s.shape[1]
    D = np.zeros((N, N))
    for i in range(N):
        D[i, i + 1:] = np.abs(s[:, i:i + 1] - s[:, i + 1:]).mean(0)
    return D + D.T


def spectral_labels(net, a, b, K):
    """MGFGCN's regions: spectral clustering of W1 value-distribution distances (official settings)."""
    from sklearn.cluster import SpectralClustering
    D = fast_w1(net.X[a:b])
    sig = np.sort(D.ravel())[(D.size - 1) // 2]                     # torch.median = lower median
    sim = np.exp(-D ** 2 / (2 * sig ** 2 + 1e-12))
    return SpectralClustering(n_clusters=min(K, net.N), affinity="precomputed", assign_labels="kmeans",
                              random_state=9, n_init=10).fit_predict(sim)


class PrototypeBank:
    """Shared Wasserstein-barycentre prototypes over the joint (when, how much) representation."""

    def __init__(self, K, tau, smooth, seed, use="both"):
        self.K, self.tau, self.smooth, self.seed, self.use = K, tau, smooth, seed, use

    def _z(self, qT, qV):
        if self.use == "time":
            return qT / self.sT
        if self.use == "value":
            return qV / self.sV
        return np.concatenate([qT / self.sT, qV / self.sV], 1)

    def fit(self, qTs, qVs, random=False):
        """K-means centres (W2 barycentres on the quantile grid) or, with random=True, the descriptors of K
        randomly chosen sensors (ablation xwarp_rand)."""
        from sklearn.cluster import KMeans
        QT, QV = np.concatenate(qTs), np.concatenate(qVs)
        self.sT = float(np.sqrt(QT.var(0).mean() + 1e-12)); self.sV = float(np.sqrt(QV.var(0).mean() + 1e-12))
        Z = self._z(QT, QV)
        if random:
            idx = np.random.default_rng(self.seed).choice(len(Z), self.K, replace=False)
            self.C = Z[idx].copy()
        else:
            self.C = KMeans(n_clusters=self.K, n_init=10, random_state=self.seed).fit(Z).cluster_centers_
        self.s0 = float(np.median(self._d2(Z).min(1))) + 1e-12
        return self

    def _d2(self, Z):
        return ((Z[:, None, :] - self.C[None]) ** 2).mean(-1)

    def assign(self, qT, qV):
        d2 = self._d2(self._z(qT, qV))
        lg = -d2 / (self.tau * self.s0)
        lg -= lg.max(1, keepdims=True)
        P = np.exp(lg); P /= P.sum(1, keepdims=True)
        P = (1 - self.smooth) * P + self.smooth / self.K
        return P.astype(np.float32), float(np.sqrt(d2.min(1)).mean())

    def state(self):
        return dict(K=self.K, tau=self.tau, smooth=self.smooth, seed=self.seed, sT=self.sT, sV=self.sV,
                    C=self.C.tolist(), s0=self.s0, use=self.use)

    @classmethod
    def from_state(cls, s):
        b = cls(s["K"], s["tau"], s["smooth"], s["seed"], s.get("use", "both"))
        b.sT, b.sV, b.C, b.s0 = s["sT"], s["sV"], np.asarray(s["C"]), s["s0"]
        return b


# =================================================================================================
# MGFGCN blocks (same equations as the official spatial_block.py / temporal_block.py), with the
# node-specific factors supplied from outside so they can be tables (MGFGCN) or generated (XWARP)
# =================================================================================================
class SpatialGraph(nn.Module):
    def __init__(self, sdim, hid, N_t, num=None):
        super().__init__()
        self.norm = 1 / math.sqrt(hid)
        self.weight_t = nn.Parameter(torch.randn(N_t, sdim[0]))
        self.k = nn.Parameter(torch.randn(sdim[0], sdim[1], sdim[2]))
        if num is not None:                                          # region branch: K own factors
            self.weight_n = nn.Parameter(torch.randn(num, sdim[1]))
            self.n_emb = nn.Parameter(torch.randn(1, hid, num, sdim[2]))

    def forward(self, x, t, node=None):
        wn, ne = (self.weight_n, self.n_emb) if node is None else (node["wn"], node["ne"])
        x = x + ne
        adp1 = torch.einsum("ab,bcd->acd", self.weight_t[t], self.k)
        adp2 = F.softmax(torch.einsum("ec,acd->aed", wn, adp1), dim=2)
        e = torch.einsum("ncvl,nvl->ncv", x, adp2)
        return F.softmax(F.relu(torch.matmul(e.transpose(1, 2), e) * self.norm), dim=2)


class TemporalGraph(nn.Module):
    def __init__(self, layers, N_t, tdim, num=None):
        super().__init__()
        self.nodetime = nn.Parameter(torch.randn(layers, N_t, tdim[0]))
        self.k = nn.Parameter(torch.randn(layers, tdim[0], tdim[1], tdim[2], tdim[3]))
        if num is not None:
            self.nodenum = nn.Parameter(torch.randn(layers, num, tdim[1]))

    def forward(self, i, t, node=None):
        nn_i = self.nodenum[i] if node is None else node["tn"][i]
        adp1 = torch.einsum("ad,defg->aefg", self.nodetime[i][t], self.k[i])
        adp2 = torch.einsum("he,aefg->ahfg", nn_i, adp1)
        return F.softmax(F.relu(torch.einsum("ahbc,ahdc->ahbd", adp2, adp2)), dim=3)


class STBlock(nn.Module):
    def __init__(self, cfg, sdim, tdim, num=None):
        super().__init__()
        self.drop = cfg["drop"]
        self.sg = SpatialGraph(sdim, cfg["hid"], cfg["N_t"], num)
        self.tg = TemporalGraph(cfg["layers"], cfg["N_t"], tdim, num)
        self.linear = nn.Conv2d(cfg["hid"], cfg["hid"], (1, 1))

    def forward(self, x, i, t, node=None):
        xs = F.dropout(torch.einsum("ncvl,nvw->ncwl", x, self.sg(x, t, node)), self.drop, self.training)
        xt = F.dropout(torch.einsum("ncvl,nvlw->ncvw", x, self.tg(i, t, node)), self.drop, self.training)
        return torch.cat([self.linear(x), xs, xt], dim=1)


# =================================================================================================
# Node-specific factors
# =================================================================================================
class NodeTable(nn.Module):
    """MGFGCN's free tables for one network (official random-normal initialisation)."""

    def __init__(self, cfg, N):
        super().__init__()
        self.wn = nn.Parameter(torch.randn(N, cfg["sdim_node"][1]))
        self.ne = nn.Parameter(torch.randn(1, cfg["hid"], N, cfg["T"]))
        self.tn = nn.Parameter(torch.randn(cfg["layers"], N, cfg["tdim_node"][1]))

    def forward(self, ctx, train):
        return dict(wn=self.wn, ne=self.ne, tn=self.tn)


class NodeGenerator(nn.Module):
    """C2: theta_i = sum_k S_ik Theta_k  (+ gamma * hypernet(fingerprint_i))."""

    def __init__(self, cfg, fdim, mix, hyper, useS=True):
        super().__init__()
        self.useS = useS
        K, h, T, L = cfg["K"], cfg["hid"], cfg["T"], cfg["layers"]
        sd1, td1 = cfg["sdim_node"][1], cfg["tdim_node"][1]
        self.mix, self.hyper, self.h, self.T, self.L, self.td1 = mix, hyper, h, T, L, td1
        self.noise = cfg["emb_noise"]
        if mix:
            self.th_wn = nn.Parameter(torch.randn(K, sd1))
            self.th_ne = nn.Parameter(torch.randn(K, h, T))
            self.th_tn = nn.Parameter(torch.randn(L, K, td1))
        if hyper:
            self.enc = nn.Sequential(nn.Linear(fdim + (K if useS else 0), cfg["desc_hidden"]), nn.GELU(),
                                     nn.Linear(cfg["desc_hidden"], cfg["desc_emb"]), nn.LayerNorm(cfg["desc_emb"]))
            self.h_wn = nn.Linear(cfg["desc_emb"], sd1)
            self.h_ne = nn.Linear(cfg["desc_emb"], h * T)
            self.h_tn = nn.Linear(cfg["desc_emb"], L * td1)
            self.gamma = nn.Parameter(torch.tensor(cfg["hyper_scale"] if mix else 1.0))

    def forward(self, ctx, train):
        S, f = ctx["S"], ctx["f"]
        N = S.shape[0]
        wn = ne = tn = 0.0
        if self.mix:
            wn = S @ self.th_wn
            ne = torch.einsum("nk,kht->hnt", S, self.th_ne)[None]
            tn = torch.einsum("nk,lkd->lnd", S, self.th_tn)
        if self.hyper:
            e = self.enc(torch.cat([f, S], 1) if self.useS else f)
            if train and self.noise > 0:
                e = e + self.noise * torch.randn_like(e)
            wn = wn + self.gamma * self.h_wn(e)
            ne = ne + self.gamma * self.h_ne(e).view(N, self.h, self.T).permute(1, 0, 2)[None]
            tn = tn + self.gamma * self.h_tn(e).view(N, self.L, self.td1).permute(1, 0, 2)
        return dict(wn=wn, ne=ne, tn=tn)


# =================================================================================================
# The network
# =================================================================================================
class MGNet(nn.Module):
    def __init__(self, cfg, variant, fdim=1):
        super().__init__()
        v = VARIANTS[variant]
        self.v, self.cfg = v, cfg
        h, L = cfg["hid"], cfg["layers"]
        self.L = L
        self.official = v["regions"] == "official"
        self.use_region = v["region"]
        if v["node"] == "table":
            self.tables = nn.ModuleDict()
            self.gen = None
        else:
            self.tables = None
            self.gen = NodeGenerator(cfg, fdim, mix="mix" in v["node"], hyper="hyper" in v["node"],
                                     useS=v.get("genS", True))
        self.st_node = STBlock(cfg, cfg["sdim_node"], cfg["tdim_node"])
        if self.use_region:
            self.st_reg = STBlock(cfg, cfg["sdim_region"], cfg["tdim_region"], num=cfg["K"])
            if not self.official and v.get("gate", True):           # node-wise scalar gate (WARP)
                self.gates = nn.ModuleList([nn.Conv2d(h * 6, 1, (1, 1)) for _ in range(L)])
                for g in self.gates:
                    nn.init.zeros_(g.weight); nn.init.constant_(g.bias, 2.0)
        width = h * (6 if self.use_region else 3)
        self.fuse = nn.ModuleList([nn.Conv2d(width, h, (1, 1)) for _ in range(L)])
        skip = h * 8
        self.skip_convs = nn.ModuleList([nn.Conv2d(h, skip, (1, 1)) for _ in range(L)])
        self.bn = nn.ModuleList([nn.BatchNorm2d(h) for _ in range(L)])
        self.start_conv = nn.Conv2d(1, h, (1, 1))
        self.end_conv_1 = nn.Conv2d(skip, h, (1, 1))
        self.end_conv_2 = nn.Conv2d(cfg["Q"] * h, cfg["Q"], (1, 1))

    def add_table(self, key, N, device):
        self.tables[key] = NodeTable(self.cfg, N).to(device)

    def node_factors(self, ctx):
        if self.tables is not None:
            return self.tables[ctx["key"]](ctx, self.training)
        return self.gen(ctx, self.training)

    def forward(self, inp, t, ctx):
        node = self.node_factors(ctx)
        S = ctx["S"]
        x = self.start_conv(inp)
        skip = 0
        if self.use_region:
            if self.official:                                         # MGFGCN: once, mean over n+1, gather
                x_r = torch.einsum("nk,bcnt->bckt", S, x) / (S.sum(0) + 1.0)[None, None, :, None]
            else:
                x_r = torch.einsum("nk,bcnt->bckt", S, x) / S.sum(0).clamp_min(1e-6)[None, None, :, None]
        for i in range(self.L):
            res = x
            xn = self.st_node(x, i, t, node)
            if self.use_region:
                if not self.official and i > 0 and self.v.get("repool", True):   # re-pool current node states
                    x_r = torch.einsum("nk,bcnt->bckt", S, x) / S.sum(0).clamp_min(1e-6)[None, None, :, None]
                xr = torch.einsum("nk,bckt->bcnt", S, self.st_reg(x_r, i, t))
                if not self.official and self.v.get("gate", True):
                    xr = torch.sigmoid(self.gates[i](torch.cat([xr, xn], 1))) * xr
                hcat = torch.cat([xr, xn], 1)
            else:
                hcat = xn
            x = self.bn[i](self.fuse[i](F.relu(hcat)) + res[:, :, :, -self.cfg["T"]:])
            skip = self.skip_convs[i](x) + skip
        x = F.relu(self.end_conv_1(F.relu(skip)))
        x = torch.transpose(x, 3, 2)
        x = torch.reshape(x, (x.size(0), x.size(1) * x.size(2), x.size(3), 1))
        return self.end_conv_2(x)[..., 0]                             # (B, Q, N), standardised


# =================================================================================================
# Loss and metrics (official masked formulas, labels == 0 masked)
# =================================================================================================
def _mask(y):
    m = (y != 0).float()
    m = m / m.mean().clamp_min(1e-12)
    return torch.where(torch.isnan(m), torch.zeros_like(m), m)


def masked_huber(p, y):
    e = (p - y).abs()
    return (torch.where(e > 1.0, e - 0.5, 0.5 * e ** 2) * _mask(y)).mean()


def metrics(P, Y):
    """Official evaluation: masked MAE/MAPE/RMSE per horizon, then averaged over horizons."""
    P, Y = torch.as_tensor(P), torch.as_tensor(Y)
    out = dict(per_h=[])
    for h in range(P.shape[1]):
        p, y = P[:, h], Y[:, h]
        m = _mask(y)
        mae = float((torch.abs(p - y) * m).mean())
        mape = float(torch.nan_to_num(torch.abs(p - y) / y * m, nan=0.0, posinf=0.0).mean())
        rmse = float(torch.sqrt(((p - y) ** 2 * m).mean()))
        out["per_h"].append(dict(mae=mae, mape=mape, rmse=rmse))
    for k in ("mae", "mape", "rmse"):
        out[k] = float(np.mean([r[k] for r in out["per_h"]]))
    return out


# =================================================================================================
# Contexts: everything network-specific the model needs, built from a history window
# =================================================================================================
def vdescribe(net, a, b, cfg, v, p95ref=None):
    """describe() with the descriptor options of variant v."""
    return describe(net, a, b, cfg["n_quant"], v.get("scale", "network"), p95ref, v.get("origin", 0))


def make_ctx(net, a, b, variant, bank, fnorm, cfg, device, labels=None, p95ref=None):
    v = VARIANTS[variant]
    seg = net.X[a:b]
    ctx = dict(key=net.name, net=net, mu=float(seg.mean()), sd=float(seg.std() + 1e-6), cal=v["cal"])
    f, qT, qV = vdescribe(net, a, b, cfg, v, p95ref)
    if v["regions"] in ("proto", "rand"):
        S, fit = bank.assign(qT, qV)
        ctx["proto_fit"] = fit
    elif v["regions"] == "local":                                 # ablation: same descriptors, NOT shared
        loc = PrototypeBank(min(cfg["K"], net.N), cfg["proto_tau"], cfg["prior_smooth"], 0, v.get("desc", "both"))
        S, fit = loc.fit([qT], [qV]).assign(qT, qV)
        if S.shape[1] < cfg["K"]:
            S = np.pad(S, ((0, 0), (0, cfg["K"] - S.shape[1])))
        ctx["proto_fit"] = fit
    else:
        lab = spectral_labels(net, a, b, cfg["K"]) if labels is None else labels
        ctx["labels"] = lab
        S = np.eye(cfg["K"], dtype=np.float32)[lab]
    ctx["S"] = torch.as_tensor(S, device=device)
    fz = (f - fnorm[0]) / fnorm[1] if fnorm is not None else f
    ctx["f"] = torch.as_tensor(fz.astype(np.float32), device=device)
    return ctx


def batch(net, starts, ctx, device):
    idx = starts[:, None] + np.arange(24)
    seg = net.X[idx]                                                  # (B, 24, N)
    x = (seg[:, :12] - ctx["mu"]) / ctx["sd"]
    inp = torch.as_tensor(np.ascontiguousarray(x.transpose(0, 2, 1)[:, None]), dtype=torch.float32, device=device)
    y = torch.as_tensor(seg[:, 12:], dtype=torch.float32, device=device)
    t = torch.as_tensor(net.slots(starts, ctx["cal"]), dtype=torch.long, device=device)
    return inp, t, y


def predict(model, net, starts, ctx, device, bs=64):
    model.eval()
    P, Y = [], []
    with torch.no_grad():
        for s in range(0, len(starts), bs):
            inp, t, y = batch(net, starts[s:s + bs], ctx, device)
            P.append((model(inp, t, ctx) * ctx["sd"] + ctx["mu"]).cpu()); Y.append(y.cpu())
    return torch.cat(P), torch.cat(Y)


# =================================================================================================
# Training
# =================================================================================================
def fit(model, tasks, val_tasks, cfg, device, lr, epochs, patience=None, iters=None, select=True,
        milestones=None, l2sp_ref=None, log=print, tag=""):
    """tasks: list of dict(net, starts, ctx (callable -> ctx), bs). Raw-unit masked Huber (official),
    Adam, clipping 5. select=False trains a fixed budget and keeps the final weights."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr, weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones, cfg["gamma"]) if milestones else None
    ref = None if l2sp_ref is None else {n: p.detach().clone() for n, p in model.named_parameters() if n in l2sp_ref}
    rng = np.random.default_rng(int(torch.initial_seed()) % 2 ** 31)
    best, best_state, wait = float("inf"), copy.deepcopy(model.state_dict()), 0
    for ep in range(1, epochs + 1):
        model.train()
        t0, losses = time.time(), []
        if iters:
            plan = [(k % len(tasks), rng.choice(tasks[k % len(tasks)]["starts"], tasks[k % len(tasks)]["bs"]))
                    for k in range(iters)]
        else:
            plan = []
            for j, tk in enumerate(tasks):
                p = rng.permutation(tk["starts"])
                plan += [(j, p[s:s + tk["bs"]]) for s in range(0, len(p), tk["bs"])]
            plan = [plan[i] for i in rng.permutation(len(plan))]
        for j, st in plan:
            tk = tasks[j]
            ctx = tk["ctx"]()
            inp, t, y = batch(tk["net"], st, ctx, device)
            pred = model(inp, t, ctx) * ctx["sd"] + ctx["mu"]
            loss = masked_huber(pred, y)
            if ref is not None:
                loss = loss + cfg["l2sp"] * sum(((p - ref[n]) ** 2).sum() for n, p in model.named_parameters() if n in ref)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg["clip"])
            opt.step(); losses.append(loss.item())
        if sched:
            sched.step()
        if not select:
            log(f"[{tag}] epoch {ep:03d}/{epochs} | train {np.mean(losses):.4f} | fixed budget | {time.time() - t0:.1f}s")
            continue
        v = evaluate_loss(model, val_tasks, device, cfg)
        if v < best:
            best, best_state, wait, flag = v, copy.deepcopy(model.state_dict()), 0, "BEST"
        else:
            wait += 1; flag = f"no improvement {wait}"
        log(f"[{tag}] epoch {ep:03d} | train {np.mean(losses):.4f} | val MAE {v:.4f} | {time.time() - t0:.1f}s | {flag}")
        if patience is not None and wait >= patience:
            log(f"[{tag}] early stop at epoch {ep}"); break
    if select:
        model.load_state_dict(best_state)
    return best


def evaluate_loss(model, val_tasks, device, cfg):
    vals = []
    for tk in val_tasks:
        st = tk["starts"]
        if len(st) == 0:
            continue
        if len(st) > cfg["val_cap"]:
            st = st[np.linspace(0, len(st) - 1, cfg["val_cap"]).astype(int)]
        P, Y = predict(model, tk["net"], st, tk["ctx"](), device)
        vals.append(metrics(P, Y)["mae"])
    return float(np.mean(vals)) if vals else float("inf")


def set_seed(s):
    np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# =================================================================================================
# Experiment runner (leave-one-network-out)
# =================================================================================================
class Runner:
    def __init__(self, a):
        self.a = a
        self.cfg = dict(CFG)
        if a.tiny:
            self.cfg.update(hid=8, layers=2, K=4, N_t=SPW, sdim_node=[4, 4, 12], sdim_region=[4, 3, 12],
                            tdim_node=[4, 4, 12, 6], tdim_region=[4, 3, 12, 6], n_quant=8, desc_hidden=16, desc_emb=8,
                            pre_epochs=2, iters=6, val_cap=32, ft_epochs=2, ft_small_epochs=2, sc_epochs=2,
                            sc_small_epochs=2, full_epochs=2, aug_bank=2, min_val_windows=50)
        self.device = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
        self.nets = {}
        if getattr(a, "K", None):
            self.cfg["K"] = int(a.K)
        self.mode = "loo"
        self.pool = list(a.sources) if getattr(a, "sources", None) else None
        if a.save_dir is None:                                      # never mix single- and multi-source results
            a.save_dir = "./save_xwarp_multi" if len(self.available()) >= 3 else "./save_xwarp"
        self.out = Path(a.save_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.logf = open(self.out / "log.txt", "a", encoding="utf-8")

    def log(self, msg):
        line = time.strftime("%Y-%m-%d %H:%M:%S") + " | " + msg
        print(line, flush=True); self.logf.write(line + "\n"); self.logf.flush()

    def net(self, name):
        if name not in self.nets:
            self.nets[name] = n = load_net(name, self.a.data_root) if getattr(self, "_synthetic", None) is None else self._synthetic[name]
            self.log(f"{name}: {n.L} steps x {n.N} sensors | train <{n.tr} val <{n.va} test <{n.L} | batch {n.bs}")
        return self.nets[name]

    def available(self):
        if getattr(self, "_synthetic", None) is not None:
            return list(self._synthetic)
        return [n for n in NETWORKS if (Path(self.a.data_root) / n / f"{n}.npz").exists()
                or (Path(self.a.data_root) / f"{n}.npz").exists()]

    # ------------------------------------------------------------------ paths
    def tdir(self, target):
        d = self.out / target
        d.mkdir(parents=True, exist_ok=True)
        return d

    def res_path(self, target, proto, variant, D, seed):
        pre = "dres" if self.mode == "dast" else "res"
        return self.tdir(target) / f"{pre}_{proto}_{variant}_D{D}_s{seed}.json"

    def save(self, target, proto, variant, D, seed, P, Y, extra=None):
        r = dict(code_version=CODE_VERSION, target=target, protocol=proto, variant=variant, days=D, seed=seed,
                 test=metrics(P, Y), time=time.strftime("%Y-%m-%d %H:%M:%S"), K=self.cfg["K"], **(extra or {}))
        try:                                                        # day-level MAE for paired bootstrap CIs
            Pn, Yn = np.asarray(P, np.float64), np.asarray(Y, np.float64)
            day = np.arange(len(Pn)) // SPD
            r["test_daily_mae"] = [float(np.abs(Pn[day == d_] - Yn[day == d_])[Yn[day == d_] != 0].mean())
                                   for d_ in range(int(day.max()) + 1)]
        except Exception:
            pass
        with open(self.res_path(target, proto, variant, D, seed), "w") as f:
            json.dump(r, f, indent=1)
        self.log(f"saved {proto:8s} {variant:13s} D{D} s{seed} | MAE {r['test']['mae']:.3f} RMSE {r['test']['rmse']:.3f} "
                 f"MAPE {100 * r['test']['mape']:.2f}%")

    def sources(self, target):
        avail = self.available()
        pool = self.pool if self.pool else avail
        return [s for s in pool if s != target and s in avail]

    def done(self, target, proto, variant, D, seed):
        p = self.res_path(target, proto, variant, D, seed)
        if not p.exists() or self.a.force:
            return False
        if proto in ("transfer", "zeroshot", "fewshot"):           # these depend on the source networks
            try:
                old = json.load(open(p)).get("sources")
            except Exception:
                old = None
            if old is None:                                         # result from v1.0, no source record
                self.log(f"[skip] {p.name} (legacy result without source record)"); return True
            if old != self.sources(target):
                self.log(f"[redo] {p.name}: made with sources {old}, now {self.sources(target)}")
                return False
        self.log(f"[skip] {p.name}"); return True

    def ckpt_ok(self, target, variant, seed):
        path = self.ckpt(target, variant, seed)
        if not path.exists():
            return False
        old = torch.load(path, map_location="cpu", weights_only=False).get("sources")
        if old != self.sources(target):
            self.log(f"[redo] {path.name}: pre-trained on {old}, now {self.sources(target)}")
            return False
        return True

    # ------------------------------------------------------------------ simple baselines
    def ha(self, target, D):
        if self.done(target, "ha", "ha", D, 0):
            return
        n = self.net(target); lo, hi = n.warm(D)
        tow = n.slots(np.arange(lo, hi)); m = n.X[lo:hi] > 0
        s = np.zeros((SPW, n.N)); c = np.zeros((SPW, n.N))
        np.add.at(s, tow, n.X[lo:hi] * m); np.add.at(c, tow, m)
        tod_s = np.zeros((SPD, n.N)); tod_c = np.zeros((SPD, n.N))
        np.add.at(tod_s, tow % SPD, n.X[lo:hi] * m); np.add.at(tod_c, tow % SPD, m)
        st = n.starts(n.va, n.L); fut = st[:, None] + 12 + np.arange(12)
        w = np.where(c > 0, s / np.maximum(c, 1), np.nan)[n.slots(fut)]
        d = np.where(tod_c > 0, tod_s / np.maximum(tod_c, 1), np.nan)[n.slots(fut) % SPD]
        P = np.where(np.isnan(w), np.where(np.isnan(d), n.X[lo:hi].mean(0), d), w)
        self.save(target, "ha", "ha", D, 0, torch.tensor(P, dtype=torch.float32), torch.tensor(n.X[fut]))

    def last(self, target):
        if self.done(target, "last", "last", 0, 0):
            return
        n = self.net(target); st = n.starts(n.va, n.L)
        P = np.repeat(n.X[st + 11][:, None], 12, 1)
        self.save(target, "last", "last", 0, 0, torch.tensor(P), torch.tensor(n.X[st[:, None] + 12 + np.arange(12)]))

    # ------------------------------------------------------------------ pre-training
    def ckpt(self, target, variant, seed):
        pre = "dpretrain" if self.mode == "dast" else "pretrain"
        return self.tdir(target) / f"{pre}_{variant}_s{seed}.pt"

    def pretrain(self, target, variant, seed):
        path = self.ckpt(target, variant, seed)
        if not self.a.force and self.ckpt_ok(target, variant, seed):
            self.log(f"[skip] {path.name}")
            return
        set_seed(seed)
        cfg, dev, v = self.cfg, self.device, VARIANTS[variant]
        sources = self.sources(target)
        if not sources:
            raise SystemExit(f"no source network for target {target}")
        nets = [self.net(s) for s in sources]
        self.log(f"pre-train {variant} s{seed} | target {target} | sources {sources}")
        bank, fnorm = None, None
        p95ref = None
        if v.get("scale") == "source":
            p95ref = float(np.mean([np.percentile(n.X[:n.tr][n.X[:n.tr] > 0], 95) for n in nets]))
        full = {n.name: vdescribe(n, 0, n.tr, cfg, v, p95ref) for n in nets}
        if v["regions"] in ("proto", "rand"):
            bank = PrototypeBank(cfg["K"], cfg["proto_tau"], cfg["prior_smooth"], seed, v.get("desc", "both")).fit(
                [full[n.name][1] for n in nets], [full[n.name][2] for n in nets], random=v["regions"] == "rand")
        allf = np.concatenate([full[n.name][0] for n in nets])
        fnorm = (allf.mean(0), allf.std(0) + 1e-6)
        model = MGNet(cfg, variant, fdim=allf.shape[1]).to(dev)
        tasks, vals = [], []
        rng = np.random.default_rng(seed)
        for n in nets:
            labels = spectral_labels(n, 0, n.tr, cfg["K"]) if v["regions"] in ("spec", "official") else None
            base = make_ctx(n, 0, n.tr, variant, bank, fnorm, cfg, dev, labels, p95ref)
            if model.tables is not None:
                model.add_table(n.name, n.N, dev)
            bank_ctx = [base]
            if v["aug"]:                                             # C4: short-history descriptors
                for _ in range(cfg["aug_bank"]):
                    D = int(rng.choice(cfg["aug_days"])); a0 = int(rng.integers(0, max(1, n.tr - D * SPD)))
                    bank_ctx.append(make_ctx(n, a0, a0 + D * SPD, variant, bank, fnorm, cfg, dev, labels, p95ref))
            def sampler(bc=bank_ctx, r=rng, p=cfg["aug_prob"]):
                return bc[0] if len(bc) == 1 or r.random() > p else bc[int(r.integers(1, len(bc)))]
            tasks.append(dict(net=n, starts=n.starts(0, n.tr), ctx=sampler, bs=n.bs))
            vals.append(dict(net=n, starts=n.starts(n.tr, n.va), ctx=lambda b=base: b, bs=n.bs))
        n_par = sum(p.numel() for p in model.parameters())
        self.log(f"  parameters {n_par:,} | prototypes {('shared W2 (' + bank.use + ')' if v['regions'] == 'proto' else 'random source sensors') if bank else v['regions']}")
        best = fit(model, tasks, vals, cfg, dev, cfg["lr"], cfg["pre_epochs"], None, cfg["iters"], True,
                   log=self.log, tag=f"pre-{variant}-s{seed}")
        torch.save(dict(state=model.state_dict(), variant=variant, seed=seed, cfg=cfg, sources=sources,
                        bank=None if bank is None else bank.state(), fnorm=[fnorm[0].tolist(), fnorm[1].tolist()],
                        fdim=int(allf.shape[1]), best_val=best, tables=list(model.tables.keys()) if model.tables is not None else [],
                        code_version=CODE_VERSION, p95ref=p95ref), path)
        self.log(f"saved {path.name} (best mean source val MAE {best:.3f})")

    def load(self, target, variant, seed):
        ck = torch.load(self.ckpt(target, variant, seed), map_location=self.device, weights_only=False)
        model = MGNet(ck["cfg"], variant, fdim=ck["fdim"]).to(self.device)
        for name in ck["tables"]:
            model.add_table(name, self.net(name).N, self.device)
        model.load_state_dict(ck["state"])
        bank = None if ck["bank"] is None else PrototypeBank.from_state(ck["bank"])
        fnorm = (np.asarray(ck["fnorm"][0], np.float32), np.asarray(ck["fnorm"][1], np.float32))
        return model, bank, fnorm, ck

    # ------------------------------------------------------------------ adaptation protocols
    def window(self, n, D, seed):
        """Target history used for adaptation. LOO: the D days before the test segment's validation
        boundary. DASTNet protocol: D consecutive days drawn at random (seeded) from the training segment."""
        if self.mode != "dast":
            return n.warm(D)
        length = int(round(D * SPD))
        if n.tr < length + 24:
            raise SystemExit(f"{n.name}: training segment shorter than {D} days")
        a0 = int(np.random.default_rng(1000 + seed).integers(0, n.tr - length + 1))
        return a0, a0 + length

    def split_tasks(self, n, lo, hi, ctx, epochs, patience, small):
        """LOO: train/hold-out split inside the D days. DASTNet protocol: all D days for training and the
        official validation segment for epoch selection (as in the DASTNet paper)."""
        if self.mode == "dast":
            return ([dict(net=n, starts=n.starts(lo, hi), ctx=lambda: ctx, bs=n.bs)],
                    [dict(net=n, starts=n.starts(n.tr, n.va), ctx=lambda: ctx, bs=n.bs)], epochs, patience, True)
        return self.warm_tasks(n, lo, hi, ctx, epochs, patience, small)

    def warm_tasks(self, n, lo, hi, ctx, epochs, patience, small):
        cut = lo + int(0.8 * (hi - lo))
        if len(n.starts(cut, hi)) < self.cfg["min_val_windows"]:         # too few windows to select epochs on
            return [dict(net=n, starts=n.starts(lo, hi), ctx=lambda: ctx, bs=n.bs)], [], small, None, False
        return ([dict(net=n, starts=n.starts(lo, cut), ctx=lambda: ctx, bs=n.bs)],
                [dict(net=n, starts=n.starts(cut, hi), ctx=lambda: ctx, bs=n.bs)], epochs, patience, True)

    def adapt(self, target, variant, D, seed, finetune):
        proto = "fewshot" if finetune else "zeroshot"
        if self.done(target, proto, variant, D, seed):
            return
        if not self.ckpt_ok(target, variant, seed):
            self.pretrain(target, variant, seed)
        model, bank, fnorm, ck = self.load(target, variant, seed)
        n = self.net(target); lo, hi = self.window(n, D, seed)
        ctx = make_ctx(n, lo, hi, variant, bank, fnorm, self.cfg, self.device, p95ref=ck.get("p95ref"))
        extra = dict(pretrain_best_val=ck["best_val"], sources=ck["sources"], window=[int(lo), int(hi)], mode=self.mode)
        if "proto_fit" in ctx:
            extra["target_w2_to_nearest_prototype"] = ctx["proto_fit"]
        if finetune:
            set_seed(seed)
            ref = [nm for nm, _ in model.named_parameters()]
            tr, va, ep, pat, sel = self.split_tasks(n, lo, hi, ctx, self.cfg["ft_epochs"], self.cfg["ft_patience"],
                                                    self.cfg["ft_small_epochs"])
            fit(model, tr, va, self.cfg, self.device, self.cfg["ft_lr"], ep, pat, None, sel, l2sp_ref=ref,
                log=self.log, tag=f"ft-{variant}-D{D}-s{seed}")
            extra["epoch_rule"] = "val_select" if sel else f"fixed_{ep}"
        P, Y = predict(model, n, n.starts(n.va, n.L), ctx, self.device)
        self.save(target, proto, variant, D, seed, P, Y, extra)

    def transfer(self, target, D, seed):
        """Authors' route: MGFGCN pre-trained on the sources, new target tables + spectral regions, fine-tuned."""
        if self.done(target, "transfer", "mgfgcn", D, seed):
            return
        if not self.ckpt_ok(target, "mgfgcn", seed):
            self.pretrain(target, "mgfgcn", seed)
        model, _, _, ck = self.load(target, "mgfgcn", seed)
        shared = [nm for nm, _ in model.named_parameters()]
        n = self.net(target); lo, hi = self.window(n, D, seed)
        ctx = make_ctx(n, lo, hi, "mgfgcn", None, None, self.cfg, self.device)
        model.add_table(n.name, n.N, self.device)
        set_seed(seed)
        tr, va, ep, pat, sel = self.split_tasks(n, lo, hi, ctx, self.cfg["ft_epochs"], self.cfg["ft_patience"],
                                                self.cfg["ft_small_epochs"])
        fit(model, tr, va, self.cfg, self.device, self.cfg["ft_lr"], ep, pat, None, sel, l2sp_ref=shared,
            log=self.log, tag=f"transfer-D{D}-s{seed}")
        P, Y = predict(model, n, n.starts(n.va, n.L), ctx, self.device)
        self.save(target, "transfer", "mgfgcn", D, seed, P, Y, dict(epoch_rule="val_select" if sel else f"fixed_{ep}",
                                                                   sources=ck["sources"], pretrain_best_val=ck["best_val"],
                                                                   window=[int(lo), int(hi)], mode=self.mode))

    def scratch(self, target, D, seed):
        if self.done(target, "scratch", "mgfgcn", D, seed):
            return
        set_seed(seed)
        n = self.net(target); lo, hi = self.window(n, D, seed)
        ctx = make_ctx(n, lo, hi, "mgfgcn", None, None, self.cfg, self.device)
        model = MGNet(self.cfg, "mgfgcn").to(self.device); model.add_table(n.name, n.N, self.device)
        tr, va, ep, pat, sel = self.split_tasks(n, lo, hi, ctx, self.cfg["sc_epochs"], self.cfg["sc_patience"],
                                                self.cfg["sc_small_epochs"])
        fit(model, tr, va, self.cfg, self.device, self.cfg["lr"], ep, pat, None, sel, log=self.log, tag=f"scratch-D{D}-s{seed}")
        P, Y = predict(model, n, n.starts(n.va, n.L), ctx, self.device)
        self.save(target, "scratch", "mgfgcn", D, seed, P, Y, dict(epoch_rule="val_select" if sel else f"fixed_{ep}",
                                                                  window=[int(lo), int(hi)], mode=self.mode))

    def full(self, target, seed):
        if self.done(target, "full", "mgfgcn", 0, seed):
            return
        set_seed(seed)
        n = self.net(target)
        ctx = make_ctx(n, 0, n.tr, "mgfgcn", None, None, self.cfg, self.device)
        model = MGNet(self.cfg, "mgfgcn").to(self.device); model.add_table(n.name, n.N, self.device)
        self.log(f"full MGFGCN {target} s{seed} | parameters {sum(p.numel() for p in model.parameters()):,}")
        fit(model, [dict(net=n, starts=n.starts(0, n.tr), ctx=lambda: ctx, bs=n.bs)],
            [dict(net=n, starts=n.starts(n.tr, n.va), ctx=lambda: ctx, bs=n.bs)], self.cfg, self.device,
            self.cfg["lr"], self.cfg["full_epochs"], self.cfg["full_patience"], None, True,
            milestones=self.cfg["milestones"], log=self.log, tag=f"full-s{seed}")
        P, Y = predict(model, n, n.starts(n.va, n.L), ctx, self.device)
        self.save(target, "full", "mgfgcn", 0, seed, P, Y)

    # ------------------------------------------------------------------ orchestration
    def loo(self):
        self.mode = "loo"
        avail = self.available()
        targets = self.a.targets or avail
        self.log(f"code {CODE_VERSION} | save_dir {self.out} | networks {avail}")
        if len(avail) < 2:
            raise SystemExit(f"need at least 2 networks under {self.a.data_root}; found {avail}")
        if len(avail) < 3:
            self.log("*** WARNING: fewer than 3 networks -> one source per target; shared prototypes cannot be tested ***")
        variants = self.a.variants or [v for v in VARIANTS if v != "mgfgcn"]
        protos = self.a.protocols or list(PROTOCOLS)
        days = self.a.days or list(self.cfg["days"])
        seeds = self.a.seeds or list(self.cfg["seeds"])
        full_seeds = self.a.full_seeds if self.a.full_seeds is not None else list(self.cfg["full_seeds"])
        for target in targets:
            self.log(f"========== target {target} | sources {self.sources(target)} ==========")
            if "last" in protos: self.last(target)
            if "ha" in protos:
                for D in days: self.ha(target, D)
            for seed in seeds:
                if "scratch" in protos:
                    for D in days: self.scratch(target, D, seed)
                if "transfer" in protos:
                    for D in days: self.transfer(target, D, seed)
                for v in variants:
                    if v == "mgfgcn":                                # transductive: covered by scratch/transfer/full
                        continue
                    if "zeroshot" in protos:
                        for D in days: self.adapt(target, v, D, seed, False)
                    if "fewshot" in protos:
                        for D in days: self.adapt(target, v, D, seed, True)
                if "full" in protos and seed in full_seeds:
                    self.full(target, seed)
            self.summary(target)

    def dast(self):
        """DASTNet protocol: each of PEMS04/07/08 as target, the other two as sources, D = 10 random
        consecutive target days, official validation and test segments, 15/30/60-minute horizons."""
        self.mode = "dast"
        avail = self.available()
        cand = list(self.a.targets) if self.a.targets else [t for t in self.cfg["dast_targets"]]
        if self.pool is None:
            self.pool = [t for t in self.cfg["dast_targets"] if t in avail] if getattr(self, "_synthetic", None) is None else avail
        missing = [t for t in cand if t not in avail]
        if missing:
            raise SystemExit(f"DASTNet protocol needs {missing} under {self.a.data_root}")
        variants = self.a.variants or list(self.cfg["dast_variants"])
        protos = self.a.protocols or ["scratch", "transfer", "zeroshot", "fewshot"]
        D = self.a.days[0] if self.a.days else self.cfg["dast_days"]
        seeds = self.a.seeds or list(self.cfg["seeds"])
        self.log(f"code {CODE_VERSION} | DASTNet protocol | save_dir {self.out} | D = {D} days | pool {self.pool}")
        for target in cand:
            self.log(f"========== [dast] target {target} | sources {self.sources(target)} ==========")
            for seed in seeds:
                n = self.net(target); lo, hi = self.window(n, D, seed)
                self.log(f"[dast] seed {seed}: target days = steps [{lo}, {hi}) of the training segment [0, {n.tr})")
                if "scratch" in protos: self.scratch(target, D, seed)
                if "transfer" in protos: self.transfer(target, D, seed)
                for v in variants:
                    if v == "mgfgcn":
                        continue
                    if "zeroshot" in protos: self.adapt(target, v, D, seed, False)
                    if "fewshot" in protos: self.adapt(target, v, D, seed, True)
            self.summary_dast()

    def summary_dast(self):
        """Table at 15/30/60 min next to DASTNet's published numbers (copied from its Table 1)."""
        names = {("scratch", "mgfgcn"): "MGFGCN target only", ("transfer", "mgfgcn"): "MGFGCN transfer (authors' route)"}
        L = []
        for tg in sorted(p.name for p in self.out.iterdir() if p.is_dir()):
            rows = {}
            for p in sorted((self.out / tg).glob("dres_*.json")):
                r = json.load(open(p))
                key = (r["protocol"], r["variant"], r["days"])
                rows.setdefault(key, []).append([[r["test"]["per_h"][h - 1][m] for m in ("mae", "rmse", "mape")]
                                                 for h in DAST_STEPS])
            if not rows:
                continue
            L += [f"\n## Target {tg} (DASTNet protocol; mean ± sd over seeds; MAE / RMSE / MAPE %)",
                  "| method | D | seeds | 15 min | 30 min | 60 min |", "|---|---|---|---|---|---|"]
            if tg in DASTNET_PUBLISHED:
                L.append("| DASTNet (published, 5 runs) | 10 | 5 | " + " | ".join(
                    f"{a:.2f} / {b:.2f} / {c:.2f}" for a, b, c in DASTNET_PUBLISHED[tg]) + " |")
            order = {"scratch": 0, "transfer": 1, "zeroshot": 2, "fewshot": 3}
            for (pr, v, D), vals in sorted(rows.items(), key=lambda kv: (order.get(kv[0][0], 9), kv[0][1])):
                x = np.array(vals)                                  # seeds x horizons x (mae, rmse, mape)
                mu, sd = x.mean(0), (x.std(0, ddof=1) if len(x) > 1 else np.zeros_like(x[0]))
                label = names.get((pr, v), f"{v} {pr}")
                cells = [f"{mu[h, 0]:.2f}±{sd[h, 0]:.2f} / {mu[h, 1]:.2f} / {100 * mu[h, 2]:.2f}" for h in range(len(DAST_STEPS))]
                L.append(f"| {label} | {D} | {len(x)} | " + " | ".join(cells) + " |")
        txt = "\n".join(L) if L else "no DASTNet-protocol results yet"
        print(txt)
        with open(self.out / "summary_dast.md", "w", encoding="utf-8") as f:
            f.write(txt + "\n")

    def summary(self, target=None):
        targets = [target] if target else sorted(p.name for p in self.out.iterdir() if p.is_dir())
        L = []
        for tg in targets:
            rows = {}
            for p in sorted((self.out / tg).glob("res_*.json")):
                r = json.load(open(p))
                if not str(r.get("code_version", "")).startswith("xwarp-"):
                    continue
                rows.setdefault((r["protocol"], r["variant"], r["days"]), {})[r["seed"]] = r["test"]["mae"]
            if not rows:
                continue
            L += [f"\n## Target {tg}  (MAE, mean ± sd over seeds)", "| protocol | variant | D | seeds | MAE |", "|---|---|---|---|---|"]
            order = {p: i for i, p in enumerate(("full", "ha", "last", "scratch", "transfer", "zeroshot", "fewshot"))}
            for (pr, v, D), d in sorted(rows.items(), key=lambda kv: (kv[0][2], order.get(kv[0][0], 9), kv[0][1])):
                x = np.array(list(d.values()))
                L.append(f"| {pr} | {v} | {D} | {len(x)} | {x.mean():.3f} ± {x.std(ddof=1) if len(x) > 1 else 0:.3f} |")
            for ref in (("scratch", "mgfgcn"), ("transfer", "mgfgcn")):
                L.append(f"\nPaired MAE difference vs {ref[0]} MGFGCN (negative = better):")
                for (pr, v, D), d in sorted(rows.items(), key=lambda kv: (kv[0][2], kv[0][0], kv[0][1])):
                    base = rows.get((ref[0], ref[1], D))
                    if pr not in ("zeroshot", "fewshot") or not base:
                        continue
                    diff = [d[s] - base[s] for s in d if s in base]
                    if diff:
                        L.append(f"  D={D} {pr:8s} {v:13s} {np.mean(diff):+.3f}  (better on {sum(x < 0 for x in diff)}/{len(diff)} seeds)")
        txt = "\n".join(L) if L else "no results yet"
        print(txt)
        with open(self.out / "summary.md", "w", encoding="utf-8") as f:
            f.write(txt + "\n")


# =================================================================================================
# Analyses that need no training (v1.4): prototype stability, distance to prototypes, permutation test
# =================================================================================================
def _match(CA, CB, M):
    """Hungarian matching of two prototype banks given in raw quantile units [qT | qV] (each K x 2M).
    Returns mean matched W2 of the timing block (hours) and of the value block (P95 units)."""
    from scipy.optimize import linear_sum_assignment
    wT = np.sqrt(((CA[:, None, :M] - CB[None, :, :M]) ** 2).mean(-1))
    wV = np.sqrt(((CA[:, None, M:] - CB[None, :, M:]) ** 2).mean(-1))
    cost = (wT / (np.median(wT) + 1e-12)) ** 2 + (wV / (np.median(wV) + 1e-12)) ** 2
    r, c = linear_sum_assignment(cost)
    return 24 * wT[r, c].mean(), wV[r, c].mean()


def analyze(r, max_windows=64):
    """r: a Runner. Writes <save_dir>/analysis.md."""
    cfg, M, K = r.cfg, r.cfg["n_quant"], r.cfg["K"]
    nets = {name: r.net(name) for name in r.available()}
    desc = {name: describe(n, 0, n.tr, M) for name, n in nets.items()}
    L = ["# XWARP analyses (no training)", ""]
    # 1. Prototype-bank stability across networks
    L += ["## 1. Do prototypes fitted on different networks describe the same behaviours?",
          "Banks fitted separately on each network (K-means, same K), matched one-to-one by the Hungarian method.",
          "Lower = more similar. Random baseline: K random sensors from each network, matched the same way (20 draws).", "",
          "| network A | network B | matched timing W2 (hours) | random timing W2 (hours) | matched value W2 (P95 units) | random value W2 |",
          "|---|---|---|---|---|---|"]
    names = sorted(nets)
    raw = lambda b: np.concatenate([b.C[:, :M] * b.sT, b.C[:, M:] * b.sV], 1)
    for i, A in enumerate(names):
        for B in names[i + 1:]:
            if min(nets[A].N, nets[B].N) < K:
                continue
            bA = PrototypeBank(K, 1, 0, 0).fit([desc[A][1]], [desc[A][2]])
            bB = PrototypeBank(K, 1, 0, 0).fit([desc[B][1]], [desc[B][2]])
            mT, mV = _match(raw(bA), raw(bB), M)
            rng = np.random.default_rng(0); rT, rV = [], []
            for _ in range(20):
                ia = rng.choice(nets[A].N, K, replace=False); ib = rng.choice(nets[B].N, K, replace=False)
                QA = np.concatenate([desc[A][1][ia], desc[A][2][ia]], 1)
                QB = np.concatenate([desc[B][1][ib], desc[B][2][ib]], 1)
                t, v = _match(QA, QB, M); rT.append(t); rV.append(v)
            L.append(f"| {A} | {B} | {mT:.2f} | {np.mean(rT):.2f} | {mV:.3f} | {np.mean(rV):.3f} |")
    # 2. Distance of target sensors to prototypes fitted on the other networks
    L += ["", "## 2. Are target sensors as close to the shared prototypes as source sensors are?",
          "Bank fitted on all other networks (as in leave-one-network-out). Mean distance to the nearest prototype "
          "(d = sqrt(d2), the scaled W2 of Section 4.2). Ratio near 1 = target sensors are in-distribution.", "",
          "| target | sources | source sensors | target, full history | target, 1 day | target, 10 days | ratio (1 day) |",
          "|---|---|---|---|---|---|---|"]
    for T in names:
        src = [s for s in names if s != T]
        if not src:
            continue
        bank = PrototypeBank(K, cfg["proto_tau"], cfg["prior_smooth"], 0).fit([desc[s][1] for s in src],
                                                                                 [desc[s][2] for s in src])
        d_src = np.mean([bank.assign(desc[s][1], desc[s][2])[1] for s in src])
        n = nets[T]
        d_full = bank.assign(desc[T][1], desc[T][2])[1]
        out = []
        for D in (1, 10):
            lo, hi = max(0, n.tr - D * SPD), n.tr
            _, qT, qV = describe(n, lo, hi, M)
            out.append(bank.assign(qT, qV)[1])
        L.append(f"| {T} | {', '.join(src)} | {d_src:.3f} | {d_full:.3f} | {out[0]:.3f} | {out[1]:.3f} | {out[0] / d_src:.2f} |")
    # 4. Prototype utilisation and assignment stability
    L += ["", "## 3. How many prototypes are used, and are assignments stable?",
          "Bank fitted on the other networks. Used = prototypes that are the nearest one for at least one target "
          "sensor. Effective number = exp(entropy of the mean assignment). Row entropy = mean entropy of S_i divided "
          "by log K (0 = hard, 1 = uniform). Stability = share of target sensors whose nearest prototype from 1 day "
          "(10 days) equals the one from the full training history.", "",
          "| target | used (of K) | effective number | row entropy | stability 1 day | stability 10 days |",
          "|---|---|---|---|---|---|"]
    for T in names:
        src = [s for s in names if s != T]
        if not src:
            continue
        bank = PrototypeBank(K, cfg["proto_tau"], cfg["prior_smooth"], 0).fit([desc[s][1] for s in src],
                                                                                 [desc[s][2] for s in src])
        S_full, _ = bank.assign(desc[T][1], desc[T][2])
        top = S_full.argmax(1)
        pbar = S_full.mean(0)
        eff = float(np.exp(-(pbar * np.log(pbar + 1e-12)).sum()))
        rowH = float((-(S_full * np.log(S_full + 1e-12)).sum(1) / np.log(K)).mean())
        n = nets[T]; stab = []
        for D in (1, 10):
            _, qT, qV = describe(n, max(0, n.tr - D * SPD), n.tr, M)
            stab.append(float((bank.assign(qT, qV)[0].argmax(1) == top).mean()))
        L.append(f"| {T} | {len(np.unique(top))} of {K} | {eff:.1f} | {rowH:.2f} | {100 * stab[0]:.0f}% | {100 * stab[1]:.0f}% |")
    # 3. Permutation test of Proposition 2 on saved checkpoints
    L += ["", "## 4. Permutation test (Proposition 2)",
          "Sensors of the target are shuffled, the forecast is un-shuffled and compared with the original forecast.", "",
          "| checkpoint | target | max abs difference | max forecast | relative |", "|---|---|---|---|---|"]
    found = 0
    for ck in sorted(r.out.glob("*/*pretrain_xwarp*_s*.pt")):
        try:
            st = torch.load(ck, map_location=r.device, weights_only=False)
        except Exception:
            continue
        variant = st.get("variant", "")
        if variant not in VARIANTS or VARIANTS[variant]["regions"] not in ("proto", "rand"):
            continue
        target = ck.parent.name
        if target not in nets:
            continue
        model = MGNet(st["cfg"], variant, fdim=st["fdim"]).to(r.device)
        model.load_state_dict(st["state"]); model.eval()
        bank = PrototypeBank.from_state(st["bank"])
        fnorm = (np.asarray(st["fnorm"][0], np.float32), np.asarray(st["fnorm"][1], np.float32))
        n = nets[target]; lo, hi = n.warm(3)
        starts = n.starts(n.va, n.L); starts = starts[np.linspace(0, len(starts) - 1, min(max_windows, len(starts))).astype(int)]
        ctx = make_ctx(n, lo, hi, variant, bank, fnorm, st["cfg"], r.device, p95ref=st.get("p95ref"))
        P, _ = predict(model, n, starts, ctx, r.device)
        perm = np.random.default_rng(1).permutation(n.N); inv = np.argsort(perm)
        npm = Net(n.name, n.X[:, perm], n.dow0)
        ctxp = make_ctx(npm, lo, hi, variant, bank, fnorm, st["cfg"], r.device, p95ref=st.get("p95ref"))
        Pp, _ = predict(model, npm, starts, ctxp, r.device)
        diff = float((Pp[:, :, inv] - P).abs().max()); big = float(P.abs().max())
        L.append(f"| {ck.name} | {target} | {diff:.2e} | {big:.1f} | {diff / max(big, 1e-12):.1e} |")
        found += 1
        if found >= 4:
            break
    if not found:
        L.append("| (no XWARP checkpoint found in this save_dir) | | | | |")
    txt = "\n".join(L)
    print(txt)
    with open(r.out / "analysis.md", "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    return found


def _tci(x):
    """Mean and 95% t confidence half-width over seeds."""
    from scipy import stats
    x = np.asarray(x, float)
    if len(x) < 2:
        return x.mean(), float("nan")
    return x.mean(), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def summary_seeds(r, n_boot=2000):
    """Per-seed 12-horizon MAE, mean with 95% CI over seeds, and paired differences against the authors'
    route with (i) a 95% CI over seeds and (ii) a day-level paired bootstrap CI when daily errors exist."""
    L = ["# Per-seed results and uncertainty", "",
         "MAE averaged over the 12 horizons. CI = 95% t-interval over seeds. Diff = method minus the authors' "
         "route on the same seed (negative = better). Bootstrap = 95% CI from resampling test days (v1.5 runs only).", ""]
    rng = np.random.default_rng(0)
    for tg in sorted(p.name for p in r.out.iterdir() if p.is_dir()):
        for pre, label in (("res", "leave-one-network-out"), ("dres", "DASTNet protocol")):
            rows = {}
            for p in sorted((r.out / tg).glob(f"{pre}_*.json")):
                try:
                    j = json.load(open(p))
                except Exception:
                    continue
                rows.setdefault((j["protocol"], j["variant"], j["days"]), {})[j["seed"]] = j
            if not rows:
                continue
            L += [f"## {tg} ({label})", "",
                  "| protocol | variant | D | per-seed MAE | mean ± CI | diff vs authors' route ± CI | bootstrap CI of diff |",
                  "|---|---|---|---|---|---|---|"]
            for (pr, v, D), d in sorted(rows.items(), key=lambda kv: (str(kv[0][2]), kv[0][0], kv[0][1])):
                seeds = sorted(d)
                mae = [d[s_]["test"]["mae"] for s_ in seeds]
                m, h = _tci(mae)
                ref = rows.get(("transfer", "mgfgcn", D), {})
                common = [s_ for s_ in seeds if s_ in ref]
                dtxt = btxt = ""
                if common and (pr, v) != ("transfer", "mgfgcn"):
                    diff = [d[s_]["test"]["mae"] - ref[s_]["test"]["mae"] for s_ in common]
                    dm, dh = _tci(diff)
                    dtxt = f"{dm:+.3f} ± {dh:.3f} (better on {sum(x < 0 for x in diff)}/{len(diff)})"
                    daily = [np.asarray(d[s_].get("test_daily_mae", []), float) - np.asarray(ref[s_].get("test_daily_mae", []), float)
                             for s_ in common if d[s_].get("test_daily_mae") and ref[s_].get("test_daily_mae")
                             and len(d[s_]["test_daily_mae"]) == len(ref[s_]["test_daily_mae"])]
                    if daily:
                        dd = np.mean(daily, 0)
                        bs = [rng.choice(dd, len(dd)).mean() for _ in range(n_boot)]
                        btxt = f"[{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] over {len(dd)} days"
                L.append(f"| {pr} | {v} | {D} | {' / '.join(f'{x:.2f}' for x in mae)} | {m:.3f} ± {h:.3f} | {dtxt} | {btxt} |")
            L.append("")
    txt = "\n".join(L)
    with open(r.out / "summary_seeds.md", "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print(f"wrote {r.out / 'summary_seeds.md'}")


# =================================================================================================
# Self-test on synthetic networks (runs the whole pipeline in a couple of minutes on CPU)
# =================================================================================================
def selftest(args):
    import tempfile
    rng = np.random.default_rng(0)
    nets = {}
    for k, (name, N, dow) in enumerate((("SYN_A", 18, 5), ("SYN_B", 14, 0), ("SYN_C", 16, 4))):
        L = 21 * SPD
        tod = (np.arange(L) % SPD) / SPD
        dayw = ((np.arange(L) // SPD) + dow) % 7
        X = []
        for i in range(N):
            peak = [0.33, 0.72][i % 2] + 0.02 * rng.standard_normal()
            prof = 0.15 + np.exp(-((tod - peak) / 0.06) ** 2)
            X.append(prof * [120, 380][(i // 2) % 2] * np.where(dayw >= 5, 0.6, 1.0)
                     * (1 + 0.05 * rng.standard_normal(L)))
        X = np.maximum(np.stack(X, 1), 0); X[rng.random(X.shape) < 0.01] = 0
        nets[name] = Net(name, X, dow)
    a = argparse.Namespace(**vars(args))
    a.tiny, a.save_dir, a.force, a.device = True, tempfile.mkdtemp(prefix="xwarp_selftest_"), True, "cpu"
    a.targets, a.seeds, a.days, a.full_seeds = ["SYN_C"], [0], [1, 3], [0]
    a.variants, a.protocols = list(v for v in VARIANTS if v != "mgfgcn"), list(PROTOCOLS)
    r = Runner(a)
    r._synthetic = nets
    r.cfg["K"] = 4
    r.loo()
    files = sorted(Path(a.save_dir, "SYN_C").glob("res_*.json"))
    expected = 1 + 2 + 2 + 2 + 1 + len(a.variants) * 4
    print(f"\nSELFTEST (leave-one-network-out): {len(files)} result files (expected {expected})")
    # DASTNet protocol on the same synthetic networks (other two as sources, 10 random target days)
    r.a.variants, r.a.protocols, r.a.days, r.a.targets = ["xwarp"], None, [10], ["SYN_C"]
    r.pool = None
    r.dast()
    dfiles = sorted(Path(a.save_dir, "SYN_C").glob("dres_*.json"))
    print(f"SELFTEST (DASTNet protocol): {len(dfiles)} result files (expected 4) in {a.save_dir}")
    found = analyze(r)
    print(f"SELFTEST (analyze): permutation test ran on {found} checkpoint(s)")
    ok = len(files) == expected and len(dfiles) == 4 and found > 0
    print("SELFTEST PASSED" if ok else "SELFTEST INCOMPLETE - see the log above")
    print("*** synthetic numbers are a pipeline check only ***")
    return ok


# =================================================================================================
def main(argv):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("cmd", nargs="?", default="all", choices=["all", "loo", "dast", "summary", "selftest", "analyze"])
    p.add_argument("--targets", nargs="*", choices=NETWORKS)
    p.add_argument("--variants", nargs="*", choices=list(VARIANTS))
    p.add_argument("--protocols", nargs="*", choices=list(PROTOCOLS))
    p.add_argument("--days", type=float, nargs="*")
    p.add_argument("--K", type=int, default=None, help="number of prototypes (default 24); use its own --save_dir")
    p.add_argument("--seeds", type=int, nargs="*")
    p.add_argument("--full_seeds", type=int, nargs="*")
    p.add_argument("--sources", nargs="*", choices=NETWORKS, help="networks allowed as sources (default: all available)")
    p.add_argument("--data_root", default="./data")
    p.add_argument("--save_dir", default=None, help="default ./save_xwarp_multi with 3+ networks, else ./save_xwarp")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--force", action="store_true")
    p.add_argument("--tiny", action="store_true", help="tiny model for debugging (results not meaningful)")
    a = p.parse_args(argv)
    if a.days:                                                       # 1.0 -> 1 so file names stay D1, D3 ...
        a.days = [int(d) if float(d).is_integer() else float(d) for d in a.days]
    if a.cmd == "selftest":
        return selftest(a)
    if a.cmd == "all":
        print("PLAN step 1/4: self-test")
        if not selftest(argparse.Namespace(**vars(a))):
            raise SystemExit("Self-test failed - nothing else was run. Send the output above.")
    r = Runner(a)
    if a.cmd == "all":
        r.log("PLAN step 2/4: DASTNet protocol")
        targets = a.targets
        a.targets = [t for t in (targets or CFG["dast_targets"]) if t in CFG["dast_targets"]] or None
        if a.targets:
            r.dast()
        a.targets = targets
        r.pool = list(a.sources) if a.sources else None          # back to all available networks
        r.mode = "loo"
    if a.cmd == "analyze":
        return analyze(r)
    if a.cmd == "summary":
        summary_seeds(r)
        r.summary()
        return r.summary_dast()
    if a.cmd == "dast":
        return r.dast()
    if a.cmd == "loo":
        return r.loo()
    # "all": the full plan
    r.log("PLAN step 3/4: four-network leave-one-network-out study")
    a.variants = a.variants or ["xwarp", "xwarp_nomix", "xwarp_noreg", "xwarp_spec"]
    a.protocols = a.protocols or ["scratch", "transfer", "zeroshot", "fewshot"]
    r.loo()
    r.log("PLAN step 4/4: summaries")
    r.summary()
    r.summary_dast()
    r.log("PLAN finished: send summary.md and summary_dast.md from " + str(r.out))


if __name__ == "__main__":
    main(sys.argv[1:])
