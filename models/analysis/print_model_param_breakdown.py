#!/usr/bin/env python3
"""Print per-module parameter counts for Light / Heavy / Swin multimodal (v2 defaults)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "models"))

import torch.nn as nn


def count_mod(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def count_trainable(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--swin", action="store_true", help="Load Satlas Swin (needs satlaspretrain_models)")
    args = ap.parse_args()

    from canopy_height_modal_compare.heavy_unet_02_02 import HeavyUNet, HeavyUNetConfig
    from canopy_height_modal_compare.model_unet import LightUNet

    print("=== LightUNet (12 ch, base_filters=32, depth=4) ===")
    light = LightUNet(in_channels=12, base_filters=32, depth=4, kernel_size=3)
    for child_name, child in light.named_children():
        print(f"  {child_name:12s}  {count_mod(child):>12,}  (trainable {count_trainable(child):>12,})")
    for i, d in enumerate(light.downs):
        print(f"    downs[{i}]    {count_mod(d):>12,}")
    for i, u in enumerate(light.ups):
        print(f"    ups[{i}]      {count_mod(u):>12,}")
    print(f"  TOTAL         {count_mod(light):>12,}")

    print("\n=== HeavyUNet (12 ch, base_filters=32, depth=4, upsample_factor=1) ===")
    hcfg = HeavyUNetConfig(in_channels=12, base_filters=32, depth=4, kernel_size=3)
    heavy = HeavyUNet(hcfg, upsample_factor=1)
    for child_name, child in heavy.named_children():
        print(f"  {child_name:12s}  {count_mod(child):>12,}  (trainable {count_trainable(child):>12,})")
    for i, d in enumerate(heavy.downs):
        print(f"    downs[{i}]    {count_mod(d):>12,}")
    for i, u in enumerate(heavy.ups):
        print(f"    ups[{i}]      {count_mod(u):>12,}")
    for i, s in enumerate(heavy.sr):
        print(f"    sr[{i}]       {count_mod(s):>12,}")
    print(f"  TOTAL         {count_mod(heavy):>12,}")

    if not args.swin:
        print("\n(Skip Swin: pass --swin to load Satlas encoder.)")
        return

    import satlaspretrain_models as spm

    from canopy_height_modal_compare.swin_multimodal import SwinMultiModalCanopyModel, SwinMultiModalConfig

    enc = spm.Weights().get_pretrained_model("Sentinel2_SwinB_SI_MS", device="cpu")
    for p in enc.parameters():
        p.requires_grad = False
    cfg = SwinMultiModalConfig(n_s2=9, n_aux=12)
    mm = SwinMultiModalCanopyModel(enc, cfg)

    print("\n=== SwinMultiModalCanopyModel (n_s2=9, n_aux=12) ===")
    swin_n = count_mod(mm.swin)
    print(f"  {'swin':12s}  {swin_n:>12,}  (trainable {count_trainable(mm.swin):>12,})")
    if mm.aux:
        print(f"  {'aux':12s}  {count_mod(mm.aux):>12,}  (trainable {count_trainable(mm.aux):>12,})")
        for cn, cm in mm.aux.named_children():
            print(f"    aux.{cn:10s}  {count_mod(cm):>12,}")
    if mm.fusions:
        print(f"  {'fusions (4)':12s}  {sum(count_mod(f) for f in mm.fusions):>12,}")
        for i, fb in enumerate(mm.fusions):
            print(f"    fusions[{i}]   {count_mod(fb):>12,}")
    dec_n = count_mod(mm.decoder)
    print(f"  {'decoder':12s}  {dec_n:>12,}  (trainable {count_trainable(mm.decoder):>12,})")
    for cn, cm in mm.decoder.named_children():
        print(f"    decoder.{cn:8s}  {count_mod(cm):>12,}")
    tot = count_mod(mm)
    tr = count_trainable(mm)
    print(f"  TOTAL (all)   {tot:>12,}")
    print(f"  TOTAL train   {tr:>12,}")


if __name__ == "__main__":
    main()
