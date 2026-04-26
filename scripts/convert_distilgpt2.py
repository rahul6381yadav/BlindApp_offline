#!/usr/bin/env python3
"""
convert_distilgpt2.py
─────────────────────
Converts DistilGPT2 from HuggingFace into a quantised ONNX model suitable
for offline on-device inference via ONNX Runtime for Android.

Output
------
  distilgpt2_int8.onnx        ~82 MB  (copy to app/src/main/assets/)
  gpt2_vocab.json             ~1  MB  (copy to app/src/main/assets/)
  gpt2_merges.txt             ~500KB  (copy to app/src/main/assets/)

Requirements
------------
  pip install torch transformers onnx onnxruntime

Run
---
  python scripts/convert_distilgpt2.py

Then copy the three output files into:
  app/src/main/assets/
"""

import os, sys, json, shutil, argparse
import torch
from pathlib import Path
from transformers import GPT2TokenizerFast, GPT2LMHeadModel

# ── Optional: onnxruntime for quantisation ─────────────────────────────────
try:
    from onnxruntime.quantization import quantize_dynamic, QuantType
    HAS_ORT_QUANT = True
except ImportError:
    HAS_ORT_QUANT = False
    print("WARNING: onnxruntime not found — will export FP32 ONNX only.")

OUT_DIR = Path(__file__).parent.parent / "app" / "src" / "main" / "assets"

# ──────────────────────────────────────────────────────────────────────────────
# 1.  Wrapper that returns ONLY the logits tensor (no past_key_values)
# ──────────────────────────────────────────────────────────────────────────────
class DistilGPT2LogitsOnly(torch.nn.Module):
    """Strip past_key_values from the output — keeps the ONNX graph simple."""
    def __init__(self):
        super().__init__()
        self.model = GPT2LMHeadModel.from_pretrained("distilgpt2")
        self.model.eval()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # Returns: logits  shape [batch, seq_len, vocab_size=50257]
        return self.model(input_ids, use_cache=False).logits


# ──────────────────────────────────────────────────────────────────────────────
# 2.  Export to ONNX
# ──────────────────────────────────────────────────────────────────────────────
def export_onnx(fp32_path: Path):
    print("Loading DistilGPT2 from HuggingFace …")
    model = DistilGPT2LogitsOnly()

    dummy = torch.randint(0, 50257, (1, 16), dtype=torch.long)

    print(f"Exporting FP32 ONNX → {fp32_path} …")
    torch.onnx.export(
        model,
        dummy,
        str(fp32_path),
        input_names  = ["input_ids"],
        output_names = ["logits"],
        dynamic_axes = {
            "input_ids": {0: "batch", 1: "seq_len"},
            "logits":    {0: "batch", 1: "seq_len"},
        },
        opset_version  = 14,
        do_constant_folding = True,
    )
    size_mb = fp32_path.stat().st_size / 1e6
    print(f"  FP32 model: {size_mb:.1f} MB")


# ──────────────────────────────────────────────────────────────────────────────
# 3.  INT8 dynamic quantisation
# ──────────────────────────────────────────────────────────────────────────────
def quantise(fp32_path: Path, int8_path: Path):
    if not HAS_ORT_QUANT:
        print("Skipping quantisation (onnxruntime not installed).")
        shutil.copy(fp32_path, int8_path)
        return

    print(f"Quantising to INT8 → {int8_path} …")
    quantize_dynamic(
        str(fp32_path),
        str(int8_path),
        weight_type    = QuantType.QInt8,
        optimize_model = True,
    )
    size_mb = int8_path.stat().st_size / 1e6
    print(f"  INT8 model: {size_mb:.1f} MB")


# ──────────────────────────────────────────────────────────────────────────────
# 4.  Copy tokenizer vocab files
# ──────────────────────────────────────────────────────────────────────────────
def copy_tokenizer_files(out_dir: Path):
    print("Downloading GPT-2 tokenizer files …")
    tok = GPT2TokenizerFast.from_pretrained("gpt2")

    # vocab.json
    vocab_src = Path(tok.vocab_file) if hasattr(tok, "vocab_file") else None
    if vocab_src is None or not vocab_src.exists():
        # Fall back: re-save through tokenizer API
        tmp = Path("/tmp/gpt2_tok")
        tok.save_pretrained(str(tmp))
        vocab_src  = tmp / "vocab.json"
        merges_src = tmp / "merges.txt"
    else:
        merges_src = vocab_src.parent / "merges.txt"

    shutil.copy(vocab_src,  out_dir / "gpt2_vocab.json")
    shutil.copy(merges_src, out_dir / "gpt2_merges.txt")
    print(f"  vocab.json  → {(out_dir / 'gpt2_vocab.json').stat().st_size // 1024} KB")
    print(f"  merges.txt  → {(out_dir / 'gpt2_merges.txt').stat().st_size // 1024} KB")


# ──────────────────────────────────────────────────────────────────────────────
# 5.  Quick sanity check
# ──────────────────────────────────────────────────────────────────────────────
def sanity_check(int8_path: Path):
    try:
        import onnxruntime as ort
        import numpy as np
        sess = ort.InferenceSession(str(int8_path),
                                    providers=["CPUExecutionProvider"])
        dummy = np.array([[464, 2402, 318]], dtype=np.int64)  # "Today is"
        logits = sess.run(["logits"], {"input_ids": dummy})[0]
        assert logits.shape == (1, 3, 50257), f"Unexpected shape: {logits.shape}"
        next_tok = int(logits[0, -1].argmax())
        print(f"  Sanity check passed. Next token id after 'Today is': {next_tok}")
    except Exception as e:
        print(f"  Sanity check skipped / failed: {e}")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(OUT_DIR),
                        help="Directory to write output files (default: app/src/main/assets/)")
    parser.add_argument("--skip-quant", action="store_true",
                        help="Skip INT8 quantisation, keep FP32")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fp32_path = out_dir / "distilgpt2_fp32.onnx"
    int8_path = out_dir / "distilgpt2_int8.onnx"

    export_onnx(fp32_path)

    if args.skip_quant:
        shutil.copy(fp32_path, int8_path)
        print("Skipped quantisation — copied FP32 as int8 target.")
    else:
        quantise(fp32_path, int8_path)
        fp32_path.unlink(missing_ok=True)   # remove large FP32 to save disk

    copy_tokenizer_files(out_dir)
    sanity_check(int8_path)

    print()
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print("Done! Copy these files to  app/src/main/assets/ :")
    for f in ["distilgpt2_int8.onnx", "gpt2_vocab.json", "gpt2_merges.txt"]:
        p = out_dir / f
        if p.exists():
            print(f"  {f}  ({p.stat().st_size // 1024} KB)")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")


if __name__ == "__main__":
    main()
