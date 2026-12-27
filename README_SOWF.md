# Alo_SEAL — SEAL + PLDA / Cap-Ward (CW) / SW-GCD + Unified Long-Tail Dataloaders

Fork of [Visual-AI/seal](https://github.com/Visual-AI/seal) extended with the exact same **Plug-and-Play framework** (`sowf_a6000/`) and **unified Long-Tail dataloaders/splits** (`data/`, `data_uq_idxs_bacon/`, `splits/`) used across **BaCon**, **SimGCD**, and **Alo_SelEx**.

## Added Modules
- **`sowf_a6000/spectral_filter.py`**: Closed-form OAS-shrunk class-balanced PLDA / `dual_pow` / `wiener` filter.
- **`sowf_a6000/ebward_plugin.py`**: Budget-free over-cluster & merge (`cap_ward` / `eb_ward`).
- **`sowf_a6000/swgt_losses.py`**: `OnlineSOWFBuffer` + Anchored Relational Distillation (`L_SRD`) on 768-d CLS features.
- **`sowf_a6000/eval_suite.py` & `metrics.py`**: Locked 3-seed evaluator (`HEAD`, `RAW+KM`, `RAW+CW`, `PLDA+CW`, `Hyb50+CW`) on both **Test** and **`D_U`** with Many/Med/Few.
- **`sowf_a6000/train_seal_sowf.py`**: Native SEAL trainer integrating PLDA + CW + SW-GCD across all datasets (`cub`, `aircraft`, `scars`, `cifar100`, `imagenet_100`, `herbarium_19`, `rp2k`).
- **`data/` + `data_uq_idxs_bacon/` + `splits/`**: Exact split parity with BaCon / SimGCD / Alo_SelEx (`--imb_ratio 1/10/20/50/100/150`).

## Environment Variables (`config.py`)
Override dataset roots cleanly on Linux / Kaggle / Colab / Modal / Windows:
`SEAL_CUB_ROOT`, `SEAL_AIRCRAFT_ROOT`, `SEAL_SCARS_ROOT`, `SEAL_CIFAR100_ROOT`, `SEAL_IMAGENET_ROOT`, `SEAL_HERBARIUM_ROOT`, `SEAL_RP2K_ROOT`, `SEAL_DINOV2_PATH`, `SEAL_EXP_ROOT`.

## Quick Commands
```bash
# Plain SEAL (CUB-200-LT IR=10, eval HEAD / RAW+KM / RAW+CW / PLDA+CW / Hyb50+CW)
python sowf_a6000/train_seal_sowf.py --run_name seal_cub_s0_plain --dataset cub --imb_ratio 10 --seed 0 --epochs 100 --srd_weight 0.0 --eval_epochs 15,30,60,100 --out_root dev_outputs

# NO-PLDA Control (T=I)
python sowf_a6000/train_seal_sowf.py --run_name seal_cub_s0_noplda --dataset cub --imb_ratio 10 --seed 0 --epochs 100 --srd_weight 2.0 --sowf_mode raw --auto_match_tau --anchor_alpha 1.0 --adaptive_srd --eval_epochs 15,30,60,100 --out_root dev_outputs

# SEAL + SW-GCD (dual_pow, ep0 anchor)
python sowf_a6000/train_seal_sowf.py --run_name seal_cub_s0_swgcd --dataset cub --imb_ratio 10 --seed 0 --epochs 100 --srd_weight 2.0 --sowf_mode dual_pow --sowf_refresh 0 --anchor_alpha 1.0 --adaptive_srd --eval_epochs 15,30,60,100 --out_root dev_outputs
```
(Replace `--dataset` with `aircraft`, `scars`, `cifar100`, `imagenet_100`, `herbarium_19`, or `rp2k`.)
*(Datasets without an official taxonomy tree in SEAL — `cifar100`, `imagenet_100`, `herbarium_19`, `rp2k` — automatically build a zero-leakage 2-level coarse hierarchy from epoch-0 `D_L` class centroids.)*

## Tests
```bash
python tests/test_seal_sowf.py
```
