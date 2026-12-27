"""SEAL + Online PLDA / Cap-Ward (CW) / Spectral Open-World Guided Training (SW-GCD).

Plug-and-Play integration matching BaCon, SimGCD, and Alo_SelEx (sowf-a6000-v1):
  - Supports ALL unified LT benchmarks: {cub, aircraft, scars, cifar100, imagenet_100, herbarium_19, rp2k}.
  - Supports --imb_ratio {1, 10, 20, 50, 100, 150} using the EXACT same splits (`data_uq_idxs_bacon/` & `splits/`).
  - Official SEAL hierarchy (3-level for cub/aircraft, 2-level for scars).
  - For non-hierarchical benchmarks (cifar100, imagenet_100, herbarium_19, rp2k), builds a strictly
    zero-leakage 2-level pseudo-hierarchy from epoch-0 D_L class centroids (K-means into coarse groups).
  - Module 1 (0-train post-hoc): PLDA / Hyb50 + Cap-Ward (EB-Ward) on BOTH Test and D_U.
  - Module 2 (SW-GCD, ~10 lines on 768-d CLS): OnlineSOWFBuffer + Anchored Relational Distillation (L_SRD).
  - Zero test-based checkpoint selection; strict zero-leakage (Sigma_W/T fitted strictly on D_L / D_L^val + D_U).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
from copy import deepcopy
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch.optim import SGD, lr_scheduler
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aircraft_category import get_order_family_target as get_aircraft_order_family_target
from aircraft_category import trees as aircraft_category_list
from backbone_adapter import (
    forward_blocks_from,
    forward_frozen_prefix,
    load_backbone,
    set_finetune_blocks,
    split_cls_patches,
)
from birds_category import get_order_family_target as get_birds_order_family_target
from birds_category import trees as birds_category_list
from cars_category import get_order_family_target as get_cars_order_family_target
from cars_category import trees as cars_category_list
from config import cifar_100_root
from data.augmentations import get_transform
from data.cifar import CustomCIFAR100
from data.data_utils import MergedDataset
from data.get_datasets import get_class_splits, get_datasets
from model import (
    ContrastiveLearningViewGenerator,
    DistillLoss,
    SupConLoss,
    get_params_groups,
    info_nce_logits_smooth,
    vit_threeHeads_v2,
    vit_twoHeads_v2,
)
from sowf_a6000.eval_suite import eval_locked_3seed
from sowf_a6000.spectral_filter import SpectralOpenWorldFilter
from sowf_a6000.swgt_losses import (
    OnlineSOWFBuffer,
    spectral_relational_distill_loss,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
THREE_LEVEL_DATASETS = {"cub", "aircraft"}


class _DictRemap:
    def __init__(self, mapping: Dict[int, int]) -> None:
        self.mapping = dict(mapping)

    def __call__(self, x: int) -> int:
        return self.mapping[int(x)]


class _PseudoOrderMapper:
    """Zero-leakage 2-level coarse taxonomy built strictly from epoch-0 D_L centroids."""

    def __init__(self, species_to_order: np.ndarray, num_orders: int) -> None:
        self.species_to_order = np.asarray(species_to_order, dtype=np.int64)
        self.num_orders = int(num_orders)

    def __call__(self, labels) -> torch.Tensor:
        if torch.is_tensor(labels):
            arr = labels.detach().cpu().numpy().astype(np.int64)
        else:
            arr = np.asarray(labels, dtype=np.int64)
        arr = np.clip(arr, 0, len(self.species_to_order) - 1)
        return torch.as_tensor(self.species_to_order[arr], dtype=torch.long)


class _LabelSmoothingLoss(nn.Module):
    def forward(self, inputs: torch.Tensor, target: torch.Tensor, similarity: torch.Tensor, smoothing: float = 0.5) -> torch.Tensor:
        one_hot = F.one_hot(target, inputs.size(1)).float()
        target_smooth = one_hot * (1.0 - smoothing) + smoothing * similarity
        return F.cross_entropy(inputs, target_smooth)


def _hierarchical_similarity(
    f_order: torch.Tensor,
    f_family: Optional[torch.Tensor],
    f_species: torch.Tensor,
    alpha: float = 0.3,
    beta: float = 0.3,
    gamma: float = 0.3,
    method: str = "cos",
):
    f_order = F.normalize(f_order.detach().float(), dim=-1)
    if f_family is not None:
        f_family = F.normalize(f_family.detach().float(), dim=-1)
    f_species = F.normalize(f_species.detach().float(), dim=-1)

    if method == "cos":
        sim_order = f_order @ f_order.T
        sim_family = (f_family @ f_family.T) if f_family is not None else None
        sim_species = f_species @ f_species.T
    else:
        sim_order = -torch.cdist(f_order, f_order)
        sim_family = -torch.cdist(f_family, f_family) if f_family is not None else None
        sim_species = -torch.cdist(f_species, f_species)

    def _norm_rows(m: torch.Tensor) -> torch.Tensor:
        m = (m - m.min()) / (m.max() - m.min() + 1e-10)
        return m / m.sum(dim=1, keepdim=True).clamp_min(1e-10)

    if sim_family is not None:
        sim3 = _norm_rows(alpha * sim_species + beta * sim_family + gamma * sim_order)
        sim2 = _norm_rows((beta / max(beta + gamma, 1e-8)) * sim_family + (gamma / max(beta + gamma, 1e-8)) * sim_order)
        sim1 = _norm_rows(sim_order)
        return sim1, sim2, sim3
    sim3 = _norm_rows(alpha * sim_species + gamma * sim_order)
    sim1 = _norm_rows(sim_order)
    return sim1, None, sim3


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _normalize_cifar_root(root: str, target_subfolder: str = "cifar-100-python") -> str:
    clean = str(root).rstrip("/\\")
    if clean.endswith(target_subfolder):
        return os.path.dirname(clean)
    if os.path.isdir(os.path.join(clean, target_subfolder)):
        return clean
    if os.path.isfile(os.path.join(clean, "train")) and os.path.isfile(os.path.join(clean, "test")):
        proxy_dir = os.path.join(tempfile.gettempdir(), f"seal_cifar_proxy_{os.getpid()}")
        os.makedirs(proxy_dir, exist_ok=True)
        link = os.path.join(proxy_dir, target_subfolder)
        if not os.path.exists(link):
            try:
                os.symlink(clean, link)
            except OSError:
                shutil.copytree(clean, link)
        return proxy_dir
    return clean


def _build_cifar100_lt_datasets(train_tf, test_tf, imb_ratio: int):
    """Exact BaCon / SimGCD / Alo_SelEx CIFAR-100-LT split loader using data_uq_idxs_bacon."""
    split_dir = REPO_ROOT / "data_uq_idxs_bacon" / f"cifar100_k80_imb{int(imb_ratio)}"
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Missing CIFAR-100 LT split dir: {split_dir}")
    l_k = torch.load(split_dir / "l_k_uq_idxs.pt", map_location="cpu", weights_only=False)
    u_k = torch.load(split_dir / "unl_k_uq_idxs.pt", map_location="cpu", weights_only=False)
    u_n = torch.load(split_dir / "unl_unk_uq_idxs.pt", map_location="cpu", weights_only=False)
    l_k = np.asarray(l_k.tolist() if torch.is_tensor(l_k) else l_k, dtype=np.int64)
    u_k = np.asarray(u_k.tolist() if torch.is_tensor(u_k) else u_k, dtype=np.int64)
    u_n = np.asarray(u_n.tolist() if torch.is_tensor(u_n) else u_n, dtype=np.int64)
    u_all = np.concatenate([u_k, u_n], axis=0)

    c_root = _normalize_cifar_root(cifar_100_root)
    base_tr = CustomCIFAR100(root=c_root, train=True, transform=train_tf, download=False)
    base_te = CustomCIFAR100(root=c_root, train=False, transform=test_tf, download=False)

    def _subset_cifar(src: CustomCIFAR100, idxs: np.ndarray, tf) -> CustomCIFAR100:
        ds = deepcopy(src)
        ds.data = src.data[idxs]
        ds.targets = [int(src.targets[i]) for i in idxs]
        ds.uq_idxs = idxs.copy()
        ds.transform = tf
        return ds

    lab_tr = _subset_cifar(base_tr, l_k, train_tf)
    unl_tr = _subset_cifar(base_tr, u_all, train_tf)
    unl_te = _subset_cifar(base_tr, u_all, test_tf)
    lab_te = _subset_cifar(base_tr, l_k, test_tf)
    train_dataset = MergedDataset(labelled_dataset=lab_tr, unlabelled_dataset=unl_tr)
    return train_dataset, base_te, unl_te, lab_te, 80, 100


def _stratified_holdout_indices(labels: np.ndarray, val_frac: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    tr_idx, val_idx = [], []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        if len(idx) >= 4:
            n_val = max(1, int(round(len(idx) * val_frac)))
            n_val = min(n_val, len(idx) - 2)
            val_idx.append(idx[:n_val])
            tr_idx.append(idx[n_val:])
        else:
            tr_idx.append(idx)
    return np.sort(np.concatenate(tr_idx)), np.sort(np.concatenate(val_idx))


def _clone_tail_blocks(backbone: nn.Module, grad_from_block: int):
    tail = nn.ModuleList([deepcopy(b) for b in backbone.blocks[grad_from_block:]])
    norm = deepcopy(backbone.norm)
    for m in (tail, norm):
        m.eval()
        for p in m.parameters():
            p.requires_grad = False
    return tail, norm


@torch.no_grad()
def _forward_cloned_cls(prefix_tokens: torch.Tensor, tail_blocks: nn.ModuleList, norm: nn.Module) -> torch.Tensor:
    h = prefix_tokens
    for blk in tail_blocks:
        h = blk(h)
    h = norm(h)
    cls_tok, _ = split_cls_patches(h, tail_blocks[0])
    return cls_tok


@torch.no_grad()
def extract_seal_features_and_logits(
    model: nn.Module,
    loader: DataLoader,
    use_amp: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extracts L2-normalized 768-d backbone CLS features, species head logits, and integer labels."""
    was_training = model.training
    model.eval()
    feats, logits, labels = [], [], []
    amp_ok = use_amp and DEVICE.type == "cuda"
    for batch in loader:
        x = batch[0].to(DEVICE, non_blocking=True)
        y = batch[1]
        y_np = y.cpu().numpy() if torch.is_tensor(y) else np.asarray(y)
        with torch.cuda.amp.autocast(enabled=amp_ok):
            raw_cls = model.backbone(x)
            emb = model.features(raw_cls)
            if isinstance(model, vit_threeHeads_v2):
                sp_in = emb[:, (model.feature_size // 3) * 2 : model.feature_size]
            else:
                sp_in = emb[:, model.feature_size // 2 : model.feature_size]
            _, sp_out = model.projector_fine(sp_in)
        fn = F.normalize(raw_cls.float(), dim=-1)
        feats.append(fn.cpu().numpy())
        logits.append(sp_out.float().cpu().numpy())
        labels.append(y_np.astype(np.int64).reshape(-1))
    model.train(was_training)
    return np.concatenate(feats, axis=0), np.concatenate(logits, axis=0), np.concatenate(labels, axis=0)


def _compute_scale_matched_tau(
    x_lab: np.ndarray,
    y_lab: np.ndarray,
    x_du: np.ndarray,
    tau_sowf: float,
    dual_beta: float = 0.20,
    seed: int = 0,
) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x_du), size=min(256, len(x_du)), replace=False)
    xs = x_du[idx]
    sowf = SpectralOpenWorldFilter(mode="dual_pow", shrinkage="oas", dual_beta=dual_beta, class_balanced_w=True)
    tr = sowf.fit(x_lab, y_lab, x_du)
    z_s = tr.transform(xs)
    z_r = xs / np.linalg.norm(xs, axis=-1, keepdims=True).clip(1e-12)
    mask = ~np.eye(len(xs), dtype=bool)
    std_s = float(np.std((z_s @ z_s.T)[mask]))
    std_r = float(np.std((z_r @ z_r.T)[mask]))
    ratio = max(std_r / max(std_s, 1e-6), 1e-3)
    return float(tau_sowf) * ratio, ratio


def _build_pseudo_taxonomy(xl: np.ndarray, yl: np.ndarray, num_known: int, num_species: int) -> Tuple[_PseudoOrderMapper, int]:
    """Zero-leakage coarse taxonomy by clustering ep0 D_L Known class centroids."""
    num_orders = max(4, min(30, num_known // 5))
    dim = xl.shape[1]
    centroids = np.zeros((num_known, dim), dtype=np.float32)
    for c in range(num_known):
        m = yl == c
        if m.any():
            mu = xl[m].mean(axis=0)
            centroids[c] = mu / max(float(np.linalg.norm(mu)), 1e-8)
    km = KMeans(n_clusters=num_orders, n_init=10, random_state=0).fit_predict(centroids)
    species_to_order = np.zeros(num_species, dtype=np.int64)
    species_to_order[:num_known] = km
    return _PseudoOrderMapper(species_to_order, num_orders), num_orders


def _init_hierarchy_matrices(
    dataset_name: str,
    train_classes: List[int],
    num_species: int,
    num_families: int,
    num_orders: int,
    order_family_fn: Callable,
    is_three_level: bool,
):
    known_families, known_orders = set(), set()
    if is_three_level:
        M_sf = torch.zeros(num_species, num_families, device=DEVICE)
        M_fo = torch.zeros(num_families, num_orders, device=DEVICE)
        for sp_idx in train_classes:
            o_t, f_t = order_family_fn([sp_idx])
            o_i, f_i = int(o_t.item()), int(f_t.item())
            if 0 <= sp_idx < num_species and 0 <= f_i < num_families and 0 <= o_i < num_orders:
                M_sf[sp_idx, f_i] = 1.0
                M_fo[f_i, o_i] = 1.0
                known_families.add(f_i)
                known_orders.add(o_i)
        tr_set = set(int(c) for c in train_classes)
        for sp_idx in range(num_species):
            if sp_idx not in tr_set:
                M_sf[sp_idx] = 1.0 / float(num_families)
        for f_idx in range(num_families):
            if f_idx not in known_families:
                M_fo[f_idx] = 1.0 / float(num_orders)
        return M_sf, M_fo, known_families, known_orders

    M_sf = torch.zeros(num_species, num_orders, device=DEVICE)
    for sp_idx in train_classes:
        o_t = order_family_fn([sp_idx])
        o_i = int(o_t.item())
        if 0 <= sp_idx < num_species and 0 <= o_i < num_orders:
            M_sf[sp_idx, o_i] = 1.0
            known_orders.add(o_i)
    tr_set = set(int(c) for c in train_classes)
    for sp_idx in range(num_species):
        if sp_idx not in tr_set:
            M_sf[sp_idx] = 1.0 / float(num_orders)
    return M_sf, None, known_families, known_orders


def _update_hierarchy_matrices(
    logits_species: torch.Tensor,
    logits_order: torch.Tensor,
    logits_family: Optional[torch.Tensor],
    M_sf: torch.Tensor,
    M_fo: Optional[torch.Tensor],
    train_classes: List[int],
    known_families: set,
    num_species: int,
    num_families: int,
    is_three_level: bool,
    momentum: float,
    update_thd: float,
):
    tr_set = set(int(c) for c in train_classes)
    sp_probs = F.softmax(logits_species.float(), dim=-1)
    sp_conf, sp_pred = sp_probs.max(dim=1)
    if is_three_level and logits_family is not None and M_fo is not None:
        fam_probs = F.softmax(logits_family.float(), dim=-1)
        ord_probs = F.softmax(logits_order.float(), dim=-1)
        for sp_idx in range(num_species):
            if sp_idx in tr_set:
                continue
            m = (sp_pred == sp_idx) & (sp_conf > update_thd)
            if m.any():
                avg_f = fam_probs[m].mean(dim=0)
                M_sf[sp_idx] = momentum * M_sf[sp_idx] + (1.0 - momentum) * avg_f
                M_sf[sp_idx] /= M_sf[sp_idx].sum().clamp_min(1e-8)
        fam_conf, fam_pred = fam_probs.max(dim=1)
        for f_idx in range(num_families):
            if f_idx in known_families:
                continue
            m = (fam_pred == f_idx) & (fam_conf > update_thd)
            if m.any():
                avg_o = ord_probs[m].mean(dim=0)
                M_fo[f_idx] = momentum * M_fo[f_idx] + (1.0 - momentum) * avg_o
                M_fo[f_idx] /= M_fo[f_idx].sum().clamp_min(1e-8)
    else:
        ord_probs = F.softmax(logits_order.float(), dim=-1)
        for sp_idx in range(num_species):
            if sp_idx in tr_set:
                continue
            m = sp_pred == sp_idx
            if m.any():
                avg_o = ord_probs[m].mean(dim=0)
                M_sf[sp_idx] = momentum * M_sf[sp_idx] + (1.0 - momentum) * avg_o
                M_sf[sp_idx] /= M_sf[sp_idx].sum().clamp_min(1e-8)
    return M_sf, M_fo


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SEAL + PLDA + Cap-Ward + SW-GCD Trainer")
    p.add_argument("--run_name", type=str, required=True)
    p.add_argument("--dataset", type=str, required=True,
                   choices=["cub", "aircraft", "scars", "cifar100", "imagenet_100", "herbarium_19", "rp2k"])
    p.add_argument("--imb_ratio", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--grad_from_block", type=int, default=11)
    p.add_argument("--backbone_lr", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--weight_decay", type=float, default=5e-5)
    p.add_argument("--sup_weight", type=float, default=0.35)
    p.add_argument("--memax_weight", type=float, default=1.0)
    p.add_argument("--kl_temp", type=float, default=1.5)
    p.add_argument("--kl_weight", type=float, default=1.0)
    p.add_argument("--unsupervised_smoothing", type=float, default=1.0)
    p.add_argument("--warmup_teacher_temp", type=float, default=0.07)
    p.add_argument("--teacher_temp", type=float, default=0.04)
    p.add_argument("--warmup_teacher_temp_epochs", type=int, default=30)
    p.add_argument("--warmup_epoch_matrix", type=int, default=30)
    p.add_argument("--update_thd", type=float, default=0.0)
    p.add_argument("--M_momentum", type=float, default=0.9)
    p.add_argument("--model_name", type=str, default="vit_dino_v2", choices=["vit_dino_v2", "dinov2_vitb14_reg", "dinov2_vitb14"])
    p.add_argument("--fp16", action="store_true", default=True)
    p.add_argument("--no_fp16", action="store_true", default=False)
    # --- SW-GCD / PLDA / Cap-Ward flags (identical API to sowf-a6000-v1) ---
    p.add_argument("--srd_weight", type=float, default=0.0, help=">0 activates SW-GCD Anchored Relational Distillation on 768-d CLS")
    p.add_argument("--sowf_mode", type=str, default="dual_pow", choices=["raw", "wiener", "dual_pow", "eb_sat"])
    p.add_argument("--sowf_beta", type=float, default=0.20)
    p.add_argument("--sowf_refresh", type=int, default=0, help="0=ep0-only; >0 refreshes online (T_t) every N epochs")
    p.add_argument("--srd_tau_s", type=float, default=0.15)
    p.add_argument("--srd_tau_t", type=float, default=0.10)
    p.add_argument("--anchor_alpha", type=float, default=0.35, help="Blend weight on epoch-0 anchor T_0 (1.0=pure ep0, 0.0=online T_t)")
    p.add_argument("--adaptive_srd", action="store_true", default=False)
    p.add_argument("--auto_match_tau", action="store_true", default=False)
    p.add_argument("--val_frac", type=float, default=0.0, help="Stratified holdout of D_L for unbiased Sigma_W")
    p.add_argument("--eval_epochs", type=str, default="", help="Comma-separated 1-based milestone epochs")
    p.add_argument("--out_root", type=str, required=True)
    p.add_argument("--overwrite", action="store_true", default=False)
    return p


def main() -> None:
    args = build_parser().parse_args()
    use_amp = bool(args.fp16 and not args.no_fp16 and DEVICE.type == "cuda")
    out_dir = Path(args.out_root) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "summary.json").is_file() and not args.overwrite:
        print(f"[SKIP DONE] {args.run_name} already exists. Use --overwrite to re-run.", flush=True)
        return

    os.chdir(str(REPO_ROOT))
    seed_everything(args.seed)
    if DEVICE.type == "cuda":
        torch.backends.cudnn.benchmark = True

    eval_milestones = sorted(set(int(x.strip()) for x in args.eval_epochs.split(",") if x.strip()))
    if args.epochs not in eval_milestones:
        eval_milestones.append(args.epochs)

    s_args = argparse.Namespace(
        dataset_name=args.dataset,
        imb_ratio=args.imb_ratio,
        use_ssb_splits=True,
        prop_train_labels=0.5,
        interpolation=3,
        crop_pct=0.875,
        image_size=224,
        n_views=2,
        device=DEVICE,
    )
    train_tf, test_tf = get_transform("imagenet", image_size=224, args=s_args)
    train_tf = ContrastiveLearningViewGenerator(base_transform=train_tf, n_views=2)

    if args.dataset == "cifar100":
        ir = int(args.imb_ratio or 100)
        train_dataset, test_dataset, unlabelled_test_ds, labelled_test_ds, K, C = _build_cifar100_lt_datasets(train_tf, test_tf, ir)
        train_classes_list = list(range(K))
        remap_fn = None
    else:
        s_args = get_class_splits(s_args)
        K = len(s_args.train_classes)
        C = K + len(s_args.unlabeled_classes)
        train_dataset, test_dataset, unlabelled_test_ds, datasets = get_datasets(args.dataset, train_tf, test_tf, s_args)
        orig_classes = list(s_args.train_classes) + list(s_args.unlabeled_classes)
        remap_fn = _DictRemap({int(cls): i for i, cls in enumerate(orig_classes)})
        for ds in (train_dataset.labelled_dataset, train_dataset.unlabelled_dataset, test_dataset, unlabelled_test_ds, datasets["train_labelled"]):
            if ds is not None:
                ds.target_transform = remap_fn
        labelled_test_ds = deepcopy(datasets["train_labelled"])
        labelled_test_ds.transform = test_tf
        train_classes_list = list(range(K))

    pin = DEVICE.type == "cuda"
    nw_eval = min(4, args.num_workers)
    lab_eval_loader = DataLoader(labelled_test_ds, num_workers=nw_eval, batch_size=256, shuffle=False, pin_memory=pin)
    du_eval_loader = DataLoader(unlabelled_test_ds, num_workers=nw_eval, batch_size=256, shuffle=False, pin_memory=pin)
    test_eval_loader = DataLoader(test_dataset, num_workers=nw_eval, batch_size=256, shuffle=False, pin_memory=pin)

    cov_loader = lab_eval_loader
    val_len = 0
    if args.val_frac > 0.0:
        all_lab_y = np.concatenate(
            [np.asarray(b[1].cpu() if torch.is_tensor(b[1]) else b[1], dtype=np.int64).reshape(-1) for b in lab_eval_loader],
            axis=0,
        )
        tr_idx, val_idx = _stratified_holdout_indices(all_lab_y, args.val_frac, seed=args.seed + 42)
        train_dataset.labelled_dataset = Subset(train_dataset.labelled_dataset, tr_idx)
        cov_loader = DataLoader(Subset(labelled_test_ds, val_idx), num_workers=nw_eval, batch_size=256, shuffle=False, pin_memory=pin)
        val_len = len(val_idx)

    label_len = len(train_dataset.labelled_dataset)
    unlabelled_len = len(train_dataset.unlabelled_dataset)
    sw = [1.0 if i < label_len else label_len / unlabelled_len for i in range(len(train_dataset))]
    sampler = torch.utils.data.WeightedRandomSampler(torch.DoubleTensor(sw), num_samples=len(train_dataset))
    train_loader = DataLoader(
        train_dataset, num_workers=args.num_workers, batch_size=args.batch_size,
        shuffle=False, sampler=sampler, drop_last=True, pin_memory=pin, persistent_workers=(args.num_workers > 0),
    )

    # Load DINOv2 backbone
    backbone_key = "dinov2_vitb14_reg" if args.model_name == "vit_dino_v2" else args.model_name
    backbone = load_backbone(backbone_key, pretrained=True)
    set_finetune_blocks(backbone, args.grad_from_block)

    # Official taxonomy vs zero-leakage ep0 D_L pseudo-hierarchy
    is_three_level = args.dataset in THREE_LEVEL_DATASETS
    if args.dataset == "cub":
        num_orders = max(i[1] for i in birds_category_list)
        num_families = max(i[2] for i in birds_category_list)
        order_family_fn = get_birds_order_family_target
        print("[TAXONOMY] Official 3-level CUB taxonomy", flush=True)
    elif args.dataset == "aircraft":
        num_orders = max(i[2] for i in aircraft_category_list)
        num_families = max(i[1] for i in aircraft_category_list)
        order_family_fn = get_aircraft_order_family_target
        print("[TAXONOMY] Official 3-level Aircraft taxonomy", flush=True)
    elif args.dataset == "scars":
        num_orders = max(i[1] for i in cars_category_list)
        num_families = 0
        order_family_fn = get_cars_order_family_target
        print("[TAXONOMY] Official 2-level Stanford Cars taxonomy", flush=True)
    else:
        num_orders = max(4, min(30, K // 5))
        num_families = 0
        order_family_fn = None
        print(f"[TAXONOMY] Pseudo 2-level D_L-ep0 K-means hierarchy ({num_orders} coarse groups; zero unlabeled GT)", flush=True)

    # Build SEAL model
    if is_three_level:
        model = vit_threeHeads_v2(
            backbone=backbone, in_dim=768, num_class=num_families, num_superclass=num_orders, num_fine=C, nlayers=3, feature_size=768
        ).to(DEVICE)
    else:
        model = vit_twoHeads_v2(
            backbone=backbone, in_dim=768, num_class=0, num_superclass=num_orders, num_fine=C, nlayers=3, feature_size=768
        ).to(DEVICE)

    # Extract ep0 features once for pseudo-taxonomy (if needed) + SW-GCD anchor/filter
    xl0, _, yl0 = extract_seal_features_and_logits(model, cov_loader, use_amp=use_amp)
    xu0, _, _ = extract_seal_features_and_logits(model, du_eval_loader, use_amp=use_amp)
    if order_family_fn is None:
        order_family_fn, num_orders = _build_pseudo_taxonomy(xl0, yl0, K, C)

    # Optimizer (exact SEAL lr grouping)
    params_list = []
    for mod, mod_lr in (
        (model.backbone, args.backbone_lr),
        (model.features, args.lr),
        (model.projector_super, args.lr),
        (model.projector_fine, args.lr),
    ):
        pg = get_params_groups(mod)
        for g in pg:
            g["lr"] = mod_lr
        params_list.extend(pg)
    if is_three_level:
        pg = get_params_groups(model.projector_class)
        for g in pg:
            g["lr"] = args.lr
        params_list.extend(pg)

    optimizer = SGD(params_list, momentum=0.9, weight_decay=args.weight_decay)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 1e-3)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    cluster_criterions = [
        DistillLoss(args.warmup_teacher_temp_epochs, args.epochs, 2, args.warmup_teacher_temp, args.teacher_temp)
        for _ in range(3)
    ]
    sup_con_crit = SupConLoss()
    smooth_ce = _LabelSmoothingLoss()

    M_sf, M_fo, known_families, known_orders = _init_hierarchy_matrices(
        args.dataset, train_classes_list, C, num_families, num_orders, order_family_fn, is_three_level
    )

    # SW-GCD setup (detached online T_t + epoch-0 anchor T_0 on 768-d CLS)
    use_srd = args.srd_weight > 0.0
    sowf_buf: Optional[OnlineSOWFBuffer] = None
    ep0_blocks = ep0_norm = ref_blocks = ref_norm = None
    eff_srd_weight = float(args.srd_weight)
    eff_tau_t = float(args.srd_tau_t)
    if use_srd:
        sowf_buf = OnlineSOWFBuffer(dim=768, mode=args.sowf_mode, shrinkage="oas", dual_beta=args.sowf_beta).to(DEVICE)
        ep0_blocks, ep0_norm = _clone_tail_blocks(model.backbone, args.grad_from_block)
        ref_blocks, ref_norm = _clone_tail_blocks(model.backbone, args.grad_from_block)
        st0 = sowf_buf.refresh(xl0, yl0, xu0, is_epoch0=True)
        if args.adaptive_srd:
            eff_srd_weight = float(args.srd_weight) * ((1.0 - float(st0.get("rho_w", 0.0))) ** 2)
        if args.auto_match_tau and args.sowf_mode == "raw":
            eff_tau_t, ratio = _compute_scale_matched_tau(xl0, yl0, xu0, args.srd_tau_t, dual_beta=args.sowf_beta, seed=args.seed)
            print(f"[AUTO-TAU] raw/sowf std ratio={ratio:.3f} -> eff_tau_t={eff_tau_t:.4f}", flush=True)
        print(
            f"[SOWF ep0] mode={args.sowf_mode} rho_w={st0.get('rho_w', 0.0):.3f} "
            f"eff_w={eff_srd_weight:.3f} eff_tau_t={eff_tau_t:.3f} alpha={args.anchor_alpha:.2f}",
            flush=True,
        )

    print(
        f"[START] {args.run_name} | {args.dataset} imb={args.imb_ratio} (C={C}, K={K}) | "
        f"D_L_tr={label_len} D_L_val={val_len} D_U={unlabelled_len} Test={len(test_dataset)} | "
        f"seed={args.seed} ep={args.epochs} srd={args.srd_weight} mode={args.sowf_mode} refresh={args.sowf_refresh} alpha={args.anchor_alpha}",
        flush=True,
    )

    curve_path = out_dir / "epoch_curve.csv"
    curve_rows: List[dict] = []
    t_start = time.time()

    for epoch in range(args.epochs):
        ep1 = epoch + 1
        if use_srd and args.sowf_refresh > 0 and epoch > 0 and (epoch % args.sowf_refresh == 0):
            ref_blocks, ref_norm = _clone_tail_blocks(model.backbone, args.grad_from_block)
            xl_e, _, yl_e = extract_seal_features_and_logits(model, cov_loader, use_amp=use_amp)
            xu_e, _, _ = extract_seal_features_and_logits(model, du_eval_loader, use_amp=use_amp)
            st_e = sowf_buf.refresh(xl_e, yl_e, xu_e, is_epoch0=False)
            print(f"[SOWF refresh ep={ep1}] rho_w={st_e.get('rho_w', 0.0):.3f}", flush=True)

        model.train()
        loss_sum = 0.0
        srd_sum = 0.0
        n_batches = 0
        memax_list = [0.0, 0.0, args.memax_weight]

        for batch in train_loader:
            images, class_labels, _uq_idxs, mask_lab = batch
            mask_lab = mask_lab[:, 0].to(DEVICE, non_blocking=True).bool()
            class_labels = class_labels.to(DEVICE, non_blocking=True).long()
            if is_three_level:
                order_targets, family_targets = order_family_fn(class_labels.cpu())
                order_targets = order_targets.to(DEVICE, non_blocking=True).long()
                family_targets = family_targets.to(DEVICE, non_blocking=True).long()
            else:
                order_targets = order_family_fn(class_labels.cpu()).to(DEVICE, non_blocking=True).long()
                family_targets = None
            labels_list = [order_targets, family_targets, class_labels]
            images = torch.cat(images, dim=0).to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                # Forward backbone once (prefix + grad_from_block tail) to share CLS for SW-GCD
                if use_srd:
                    prefix = forward_frozen_prefix(model.backbone, images, args.grad_from_block)
                    h = prefix
                    for blk in model.backbone.blocks[args.grad_from_block:]:
                        h = blk(h)
                    h = model.backbone.norm(h)
                    raw_cls, _ = split_cls_patches(h, model.backbone.blocks[args.grad_from_block])
                else:
                    raw_cls = model.backbone(images)

                emb = model.features(raw_cls)
                if is_three_level:
                    f1 = emb[:, : 768 // 3]
                    f2 = emb[:, 768 // 3 : (768 // 3) * 2]
                    f3 = emb[:, (768 // 3) * 2 : 768]
                    o_proj, o_out = model.projector_super(torch.cat([f1, f2.detach(), f3.detach()], dim=1))
                    fam_proj, fam_out = model.projector_class(torch.cat([f2, f3.detach()], dim=1))
                    sp_proj, sp_out = model.projector_fine(f3)
                    outputs = ((o_proj, o_out), (fam_proj, fam_out), (sp_proj, sp_out))
                else:
                    f1 = emb[:, : 768 // 2]
                    f2 = emb[:, 768 // 2 : 768]
                    o_proj, o_out = model.projector_super(torch.cat([f1, f2.detach()], dim=1))
                    sp_proj, sp_out = model.projector_fine(f2)
                    outputs = ((o_proj, o_out), (None, None), (sp_proj, sp_out))

                sim_cos = _hierarchical_similarity(outputs[0][0], outputs[1][0], outputs[2][0], method="cos")
                sim_euc = _hierarchical_similarity(outputs[0][0], outputs[1][0], outputs[2][0], method="euc")

                lam_dis = min(1.0, max(0.0, epoch / max(args.epochs - 1, 1)))
                total_cluster_loss = 0.0
                total_con_loss = 0.0

                for level in range(3):
                    if not is_three_level and level == 1:
                        continue
                    targets = labels_list[level]
                    s_proj, s_out = outputs[level]
                    t_out = s_out.detach()

                    # Clamp target IDs safely inside [0, out_dim-1]
                    max_c = s_out.size(1) - 1
                    t_lab = targets[mask_lab].clamp(0, max_c)
                    if mask_lab.any():
                        sup_logits = torch.cat([f[mask_lab] for f in (s_out / 0.1).chunk(2)], dim=0)
                        sup_labels = torch.cat([t_lab, t_lab], dim=0)
                        cls_loss = F.cross_entropy(sup_logits, sup_labels)
                    else:
                        cls_loss = s_out.new_tensor(0.0)

                    cluster_loss = cluster_criterions[level](s_out, t_out, epoch)
                    avg_probs = (s_out / 0.1).softmax(dim=1).mean(dim=0)
                    me_max_loss = -torch.sum(torch.log(avg_probs.clamp_min(1e-8) ** (-avg_probs))) + math.log(float(len(avg_probs)))
                    cluster_loss = cluster_loss + memax_list[level] * me_max_loss

                    c_log_a, c_lab_a, sim_a = info_nce_logits_smooth(features=s_proj, confusion_factor=sim_cos[level], args=s_args, similarity="cos")
                    c_loss_a = smooth_ce(c_log_a, c_lab_a, sim_a, args.unsupervised_smoothing)
                    c_log_d, c_lab_d, sim_d = info_nce_logits_smooth(features=s_proj, confusion_factor=sim_euc[level], args=s_args, similarity="euc")
                    c_loss_d = smooth_ce(c_log_d, c_lab_d, sim_d, args.unsupervised_smoothing)
                    con_loss = (1.0 - lam_dis) * c_loss_a + lam_dis * c_loss_d

                    if mask_lab.any():
                        sp_pair = torch.cat([f[mask_lab].unsqueeze(1) for f in s_proj.chunk(2)], dim=1)
                        sp_pair = F.normalize(sp_pair, dim=-1)
                        sc_loss = sup_con_crit(sp_pair, labels=t_lab)
                    else:
                        sc_loss = s_proj.new_tensor(0.0)

                    total_cluster_loss = total_cluster_loss + (1.0 - args.sup_weight) * cluster_loss + args.sup_weight * cls_loss
                    total_con_loss = total_con_loss + (1.0 - args.sup_weight) * con_loss + args.sup_weight * sc_loss

                # SEAL hierarchical KL consistency
                p_order = F.softmax(outputs[0][1] / args.kl_temp, dim=-1).clamp_min(1e-8)
                p_species = F.softmax(outputs[2][1] / args.kl_temp, dim=-1).clamp_min(1e-8)
                if is_three_level:
                    p_family = F.softmax(outputs[1][1] / args.kl_temp, dim=-1).clamp_min(1e-8)
                    inf_fam = (p_species @ M_sf).clamp_min(1e-8)
                    inf_ord = (p_family @ M_fo).clamp_min(1e-8)
                    kl_loss = (
                        F.kl_div(p_family.log(), inf_fam, reduction="batchmean")
                        + F.kl_div(p_order.log(), inf_ord, reduction="batchmean")
                    )
                else:
                    inf_ord = (p_species @ M_sf).clamp_min(1e-8)
                    kl_loss = F.kl_div(p_order.log(), inf_ord, reduction="batchmean")

                loss = total_cluster_loss + total_con_loss + args.kl_weight * kl_loss

                # --- Module 2: SW-GCD (Anchored Relational Distillation on 768-d CLS) ---
                srd_val = 0.0
                if use_srd and sowf_buf is not None:
                    with torch.no_grad():
                        z_ref = _forward_cloned_cls(prefix, ref_blocks, ref_norm)
                        z_ep0 = _forward_cloned_cls(prefix, ep0_blocks, ep0_norm) if args.anchor_alpha > 0.0 else None
                    l_srd = spectral_relational_distill_loss(
                        raw_cls, z_ref, sowf_buf, z_ep0=z_ep0,
                        n_views=2, tau_student=args.srd_tau_s, tau_teacher=eff_tau_t,
                        anchor_alpha=args.anchor_alpha, cross_view=True,
                    )
                    loss = loss + eff_srd_weight * l_srd
                    srd_val = float(l_srd.item())

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_sum += float(loss.item())
            srd_sum += srd_val
            n_batches += 1

        scheduler.step()

        # Update hierarchy transfer matrices M on D_U (every epoch, exact SEAL logic)
        if ep1 in eval_milestones or (ep1 % 10 == 0):
            model.eval()
            all_sp, all_or, all_fam = [], [], []
            with torch.no_grad(), torch.cuda.amp.autocast(enabled=use_amp):
                for b in du_eval_loader:
                    x = b[0].to(DEVICE, non_blocking=True)
                    o_t = model(x)
                    all_or.append(o_t[0][1].float())
                    if is_three_level:
                        all_fam.append(o_t[1][1].float())
                    all_sp.append(o_t[2][1].float())
            m_mom = 0.0 if epoch < args.warmup_epoch_matrix else args.M_momentum
            M_sf, M_fo = _update_hierarchy_matrices(
                torch.cat(all_sp), torch.cat(all_or),
                torch.cat(all_fam) if is_three_level else None,
                M_sf, M_fo, train_classes_list, known_families,
                C, num_families, is_three_level, m_mom, args.update_thd,
            )

        if ep1 in eval_milestones:
            xl, _, yl = extract_seal_features_and_logits(model, cov_loader, use_amp=use_amp)
            xu, lu, yu = extract_seal_features_and_logits(model, du_eval_loader, use_amp=use_amp)
            xt, lt, yt = extract_seal_features_and_logits(model, test_eval_loader, use_amp=use_amp)
            ev = eval_locked_3seed(
                xl, yl, xu, yu, xt, yt,
                C=C, K=K,
                logits_du=lu, logits_test=lt,
                seeds=(0, 1, 2),
                include_hyb50=True,
                xl_cov=xl, yl_cov=yl,
            )
            elapsed = (time.time() - t_start) / 60.0
            row = {
                "epoch": ep1,
                "loss": round(loss_sum / max(n_batches, 1), 4),
                "l_srd": round(srd_sum / max(n_batches, 1), 4),
                "elapsed_min": round(elapsed, 2),
                **ev,
            }
            curve_rows.append(row)
            with curve_path.open("w", newline="", encoding="utf-8") as fp:
                w = csv.DictWriter(fp, fieldnames=list(curve_rows[0].keys()))
                w.writeheader()
                w.writerows(curve_rows)
            print(
                f"[EP {ep1:3d}/{args.epochs}] loss={row['loss']:.3f} srd={row['l_srd']:.3f} ({elapsed:.1f}m) | "
                f"Test: HEAD={ev.get('head_te_mac', -1):.2f} RAW+KM={ev.get('raw_te_km', -1):.2f} "
                f"RAW+CW={ev.get('raw_te_cw', -1):.2f} PLDA+CW={ev.get('plda_te_cw', -1):.2f} "
                f"Hyb50={ev.get('hyb50_te_cw', -1):.2f} | "
                f"DU: RAW+CW={ev.get('raw_du_cw_mac', -1):.2f} PLDA+CW={ev.get('plda_du_cw_mac', -1):.2f}",
                flush=True,
            )

    # Save final compact float16 features + summary.json
    np.savez_compressed(
        out_dir / "final_features.npz",
        xl=xl.astype(np.float16), yl=yl.astype(np.int64),
        xu=xu.astype(np.float16), lu=lu.astype(np.float16), yu=yu.astype(np.int64),
        xt=xt.astype(np.float16), lt=lt.astype(np.float16), yt=yt.astype(np.int64),
        num_known=np.int32(K), num_classes=np.int32(C),
    )
    summary = {
        "run_name": args.run_name,
        "host": "SEAL",
        "dataset": args.dataset,
        "imb_ratio": args.imb_ratio,
        "seed": args.seed,
        "epochs": args.epochs,
        "srd_weight": args.srd_weight,
        "sowf_mode": args.sowf_mode,
        "anchor_alpha": args.anchor_alpha,
        "sowf_refresh": args.sowf_refresh,
        "adaptive_srd": args.adaptive_srd,
        "final_metrics": curve_rows[-1] if curve_rows else {},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Saved summary & features to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
