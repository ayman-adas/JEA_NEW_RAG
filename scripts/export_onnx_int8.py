"""
Export & Quantize BGE-M3 and BGE-Reranker-Large to ONNX Runtime INT8 for Intel CPU Acceleration.
Usage:
    py -3.14 scripts/export_onnx_int8.py [--embed] [--rerank]
"""
import argparse
import logging
from pathlib import Path

# Shim torch < 2.4 / < 2.5 compatibility with optimum and onnxruntime (rms_norm, int4, uint4, int2, uint2)
import torch
if not hasattr(torch, "rms_norm"):
    def _rms_norm_shim(input, normalized_shape, weight=None, eps=1e-5):
        variance = input.pow(2).mean(-1, keepdim=True)
        x = input * torch.rsqrt(variance + eps)
        return x * weight if weight is not None else x
    torch.rms_norm = _rms_norm_shim

if not hasattr(torch, "int4"):
    torch.int4 = torch.int8
if not hasattr(torch, "uint4"):
    torch.uint4 = torch.uint8
if not hasattr(torch, "int2"):
    torch.int2 = torch.int8
if not hasattr(torch, "uint2"):
    torch.uint2 = torch.uint8

from optimum.onnxruntime import ORTModelForFeatureExtraction, ORTModelForSequenceClassification, ORTQuantizer
from optimum.onnxruntime.configuration import AutoQuantizationConfig
from transformers import AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("export_onnx")


def export_and_quantize(model_id: str, out_dir: str, task: str = "embed"):
    out_path = Path(out_dir)
    fp32_path = Path(f"{out_dir}_fp32")
    if out_path.exists() and any(out_path.iterdir()):
        logger.info("Target model directory %s already exists. Skipping export.", out_path)
        return

    logger.info("Step 1/3: Exporting %s (%s) to ONNX FP32 at %s...", model_id, task, fp32_path)
    cls = ORTModelForFeatureExtraction if task == "embed" else ORTModelForSequenceClassification
    model = cls.from_pretrained(model_id, export=True)
    model.save_pretrained(str(fp32_path))

    logger.info("Step 2/3: Quantizing to INT8 with AVX2/AVX512 CPU acceleration at %s...", out_path)
    quantizer = ORTQuantizer.from_pretrained(str(fp32_path))
    qconfig = AutoQuantizationConfig.avx2(is_static=False, per_channel=True)
    quantizer.quantize(save_dir=str(out_path), quantization_config=qconfig)

    logger.info("Step 3/3: Saving tokenizer and metadata to %s...", out_path)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.save_pretrained(str(out_path))
    import json
    (out_path / "model_meta.json").write_text(
        json.dumps({"source_model": model_id, "task": task}, indent=2), encoding="utf-8"
    )

    logger.info("Export and INT8 quantization for %s completed successfully!", model_id)


def main():
    parser = argparse.ArgumentParser(description="Export BGE models to ONNX INT8")
    parser.add_argument("--embed", action="store_true", default=True, help="Export BAAI/bge-m3")
    parser.add_argument("--rerank", action="store_true", default=True, help="Export BAAI/bge-reranker-v2-m3")
    args = parser.parse_args()

    if args.embed:
        export_and_quantize("BAAI/bge-m3", "models/bge-m3-int8", task="embed")
    if args.rerank:
        export_and_quantize("BAAI/bge-reranker-v2-m3", "models/bge-reranker-int8", task="rerank")


if __name__ == "__main__":
    main()
