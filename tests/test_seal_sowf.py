"""CPU smoke tests verifying SEAL + PLDA + Cap-Ward + SW-GCD + unified LT dataloaders."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.get_datasets import get_class_splits, get_dataset_funcs
from model import vit_threeHeads_v2, vit_twoHeads_v2
from sowf_a6000.ebward_plugin import eb_ward_merge
from sowf_a6000.spectral_filter import SpectralOpenWorldFilter
from sowf_a6000.swgt_losses import OnlineSOWFBuffer, spectral_relational_distill_loss


class _DummyBackbone(torch.nn.Module):
    def __init__(self, dim: int = 768) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(16, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


def test_class_splits_and_registry() -> None:
    expected = {"cub", "aircraft", "scars", "cifar100", "imagenet_100", "herbarium_19", "rp2k", "pets"}
    assert expected.issubset(set(get_dataset_funcs.keys()))
    for ds in ("cub", "aircraft", "scars", "cifar100", "imagenet_100", "herbarium_19", "rp2k"):
        ns = argparse.Namespace(dataset_name=ds, use_ssb_splits=True)
        ns = get_class_splits(ns)
        assert len(ns.train_classes) > 0 and len(ns.unlabeled_classes) > 0


def test_plda_capward_and_swgcd_with_seal_heads() -> None:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    dim, K, C = 768, 10, 20

    # Synthetic clustered embeddings for PLDA + Cap-Ward
    centers = rng.normal(size=(C, dim)).astype(np.float32)
    centers /= np.linalg.norm(centers, axis=-1, keepdims=True)
    xl = np.vstack([centers[c] + 0.1 * rng.normal(size=(6, dim)) for c in range(K)]).astype(np.float32)
    yl = np.repeat(np.arange(K, dtype=np.int64), 6)
    xu = np.vstack([centers[c] + 0.1 * rng.normal(size=(8, dim)) for c in range(C)]).astype(np.float32)

    sowf = SpectralOpenWorldFilter(mode="dual_pow", shrinkage="oas", class_balanced_w=True)
    tr = sowf.fit(xl, yl, xu)
    zu = tr.transform(xu)
    assert zu.shape == xu.shape and np.isfinite(zu).all()

    cw = eb_ward_merge(zu, num_classes=C, xl=tr.transform(xl), yl=yl, mode="eb_ward", seed=0)
    assert cw["pred"].shape == (len(xu),)

    from sowf_a6000.eval_suite import eval_locked_3seed
    yu = np.repeat(np.arange(C, dtype=np.int64), 8)
    lt = rng.normal(size=(len(xu), C)).astype(np.float32)
    ev = eval_locked_3seed(xl, yl, xu, yu, xu, yu, C=C, K=K, logits_du=lt, logits_test=lt, seeds=(0,), include_hyb50=True)
    assert "raw_te_cw" in ev and "plda_te_cw" in ev and "hyb50_te_cw" in ev and "head_te_mac" in ev

    buf = OnlineSOWFBuffer(dim=dim, mode="dual_pow").cpu()
    buf.refresh(xl, yl, xu, is_epoch0=True)

    # SEAL 3-level & 2-level forward + SW-GCD L_SRD backward
    x_in = torch.randn(16, 16)
    for model in (
        vit_threeHeads_v2(_DummyBackbone(dim), in_dim=dim, num_class=8, num_superclass=4, num_fine=C, nlayers=2),
        vit_twoHeads_v2(_DummyBackbone(dim), in_dim=dim, num_class=0, num_superclass=4, num_fine=C, nlayers=2),
    ):
        cls_feat = model.backbone(x_in)
        emb = model.features(cls_feat)
        sp_in = emb[:, (dim // 3) * 2 :] if isinstance(model, vit_threeHeads_v2) else emb[:, dim // 2 :]
        _, sp_out = model.projector_fine(sp_in)
        l_srd = spectral_relational_distill_loss(cls_feat, cls_feat.detach(), buf, z_ep0=cls_feat.detach(), n_views=2)
        assert torch.isfinite(l_srd) and sp_out.shape == (16, C)
        (l_srd + sp_out.pow(2).mean()).backward()


def test_split_files_present() -> None:
    assert (ROOT / "data_uq_idxs_bacon" / "cifar100_k80_imb50" / "l_k_uq_idxs.pt").is_file()
    assert (ROOT / "data_uq_idxs_bacon" / "cub200_ssb_k100_imb10" / "l_k_uq_idxs.pt").is_file()
    assert (ROOT / "splits" / "imagenet100" / "imageNet_100_LT_train_cmc.txt").is_file()


if __name__ == "__main__":
    test_class_splits_and_registry()
    test_plda_capward_and_swgcd_with_seal_heads()
    test_split_files_present()
    print("ALL SEAL + PLDA + CW + SW TESTS PASSED!")
