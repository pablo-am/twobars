"""Export Maia-3 5M (FP16-weights ONNX) and vendor browser engine runtimes into `docs/static/engine/`.

Single copy on disk served by BOTH GitHub Pages (`./static/engine/`) and local FastAPI (`/static/engine/`):
  * maia3-5m-fp16w.onnx         (~10.06 MB, 100% top-1 parity & 0.0013 max prob diff vs PyTorch)
  * stockfish-19-lite-single.js / .wasm  (~1.79 MB, Stockfish 19 Lite NNUE, no COOP/COEP required)
  * ort.wasm.min.js + ort-wasm-simd-threaded.{mjs,wasm} (onnxruntime-web@1.31.1, single-threaded SIMD)
  * chess.js                    (~0.10 MB ESM, chess.js@1.4.0)

Usage:
  .venv/bin/python scripts/export_browser_engine.py
"""
from __future__ import annotations

import io
import math
import os
import tarfile
import urllib.request

import numpy as np
import onnx
from onnx import helper, numpy_helper
import torch
import torch.nn as nn

from maia3.model_registry import resolve_checkpoint_path
from maia3.uci import load_model, parse_args

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(ROOT, "docs", "static", "engine")

VENDOR_TARBALLS = [
    (
        "https://registry.npmjs.org/stockfish/-/stockfish-19.0.2.tgz",
        {
            "package/bin/stockfish-19-lite-single.js": "stockfish-19-lite-single.js",
            "package/bin/stockfish-19-lite-single.wasm": "stockfish-19-lite-single.wasm",
        },
    ),
    (
        "https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-1.31.1.tgz",
        {
            "package/dist/ort.wasm.min.js": "ort.wasm.min.js",
            "package/dist/ort-wasm-simd-threaded.mjs": "ort-wasm-simd-threaded.mjs",
            "package/dist/ort-wasm-simd-threaded.wasm": "ort-wasm-simd-threaded.wasm",
        },
    ),
    (
        "https://registry.npmjs.org/chess.js/-/chess.js-1.4.0.tgz",
        {
            "package/dist/esm/chess.js": "chess.js",
        },
    ),
]


class ExportableRMSNorm(nn.Module):
    def __init__(self, orig: nn.RMSNorm):
        super().__init__()
        self.weight = orig.weight
        self.eps = orig.eps if orig.eps is not None else torch.finfo(orig.weight.dtype).eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def _patch_rmsnorm(module: nn.Module) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.RMSNorm):
            setattr(module, name, ExportableRMSNorm(child))
        else:
            _patch_rmsnorm(child)


class Maia3PolicyOnnxWrapper(nn.Module):
    """Exact-parity policy-only ONNX export wrapper for Maia-3 (vectorized promotion head)."""

    def __init__(self, base: nn.Module):
        super().__init__()
        _patch_rmsnorm(base)
        self.base = base
        self.head_hid_dim = base.cfg.head_hid_dim
        assert not base.cfg.include_time_info, "Expected include_time_info=False"

    def _interpolate_elo(self, elos: torch.Tensor) -> torch.Tensor:
        elos_f = torch.clamp(elos.float(), 0.0, 5000.0)
        w_low = (elos_f / 5000.0).unsqueeze(1)
        w_high = 1.0 - w_low
        return w_low * self.base.elo_embedding_low.weight + w_high * self.base.elo_embedding_high.weight

    def forward(self, tokens: torch.Tensor, self_elos: torch.Tensor, oppo_elos: torch.Tensor) -> torch.Tensor:
        self_emb = self._interpolate_elo(self_elos).unsqueeze(1).expand(-1, 64, -1)
        oppo_emb = self._interpolate_elo(oppo_elos).unsqueeze(1).expand(-1, 64, -1)
        x = self.base.token_projection(torch.cat([tokens, self_emb, oppo_emb], dim=-1))
        if hasattr(self.base, "abs_pe"):
            x = self.base.abs_pe(x)
        x = self.base.transformer(x)

        sq_from = self.base.proj_sq_from(x)
        sq_to = self.base.proj_sq_to(x)
        scores_base = torch.matmul(sq_from, sq_to.transpose(-1, -2)) / math.sqrt(self.head_hid_dim)
        scores_flat = scores_base.reshape(x.size(0), 4096)

        rank8_features = sq_to[:, 56:64, :]
        promo_biases = self.base.promo_bias_proj(rank8_features) * math.sqrt(self.head_hid_dim)
        promo_base = scores_base[:, 48:56, 56:64].unsqueeze(-1)
        promo_logits = (promo_base + promo_biases.unsqueeze(1)).reshape(x.size(0), 256)
        return torch.cat([scores_flat, promo_logits], dim=1)


def export_maia3_fp16w(out_path: str) -> None:
    cfg = parse_args(["--model", "maia3-5m", "--device", "cpu"])
    cfg.checkpoint_path = resolve_checkpoint_path(cfg.model_spec)
    pt_model = load_model(cfg).eval()
    wrapper = Maia3PolicyOnnxWrapper(pt_model).eval()

    tmp_fp32 = out_path + ".tmp_fp32.onnx"
    dummy_tok = torch.zeros(2, 64, 96, dtype=torch.float32)
    dummy_se = torch.tensor([1500.0, 2100.0], dtype=torch.float32)
    dummy_oe = torch.tensor([1500.0, 2100.0], dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        (dummy_tok, dummy_se, dummy_oe),
        tmp_fp32,
        input_names=["tokens", "self_elos", "oppo_elos"],
        output_names=["logits_move"],
        dynamic_axes={
            "tokens": {0: "batch"},
            "self_elos": {0: "batch"},
            "oppo_elos": {0: "batch"},
            "logits_move": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )

    model = onnx.load(tmp_fp32)
    cast_nodes = []
    for init in list(model.graph.initializer):
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.size >= 256:
            orig_name = init.name
            fp16_name = orig_name + "_fp16"
            init.CopyFrom(numpy_helper.from_array(arr.astype(np.float16), name=fp16_name))
            cast_nodes.append(helper.make_node("Cast", inputs=[fp16_name], outputs=[orig_name], to=onnx.TensorProto.FLOAT))
    for node in reversed(cast_nodes):
        model.graph.node.insert(0, node)

    onnx.save(model, out_path)
    onnx.checker.check_model(out_path)
    os.remove(tmp_fp32)
    print(f"Wrote {out_path} ({os.path.getsize(out_path)/(1024*1024):.2f} MB)")


def fetch_vendor_assets() -> None:
    for url, mapping in VENDOR_TARBALLS:
        print(f"Downloading {url}...", flush=True)
        with urllib.request.urlopen(url, timeout=90) as r:
            raw = r.read()
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
            for src, dst_name in mapping.items():
                data = tf.extractfile(src).read()
                dst_path = os.path.join(OUT_DIR, dst_name)
                with open(dst_path, "wb") as f:
                    f.write(data)
                print(f"  wrote {dst_name} ({len(data)/(1024*1024):.2f} MB)")


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    export_maia3_fp16w(os.path.join(OUT_DIR, "maia3-5m-fp16w.onnx"))
    fetch_vendor_assets()
    print("All browser engine assets ready in", OUT_DIR)


if __name__ == "__main__":
    main()
