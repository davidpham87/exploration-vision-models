"""Static-shape LiteRT export (litert-torch) and FP16/INT8 quantization."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path
from typing import Any, Dict, List, Sequence

from PIL import Image, ImageOps


def load_calibration_tensors(
    tar_path: Path, size: int = 512, limit: int = 200
) -> List[Any]:
    """Load calibration images from a tar archive as [-1, 1] NCHW arrays."""
    import numpy as np
    samples: List[Any] = []
    with tarfile.open(tar_path, "r") as tf:
        for member in tf.getmembers():
            if len(samples) >= limit or not member.isfile():
                continue
            f = tf.extractfile(member)
            if f is None:
                continue
            im = Image.open(io.BytesIO(f.read())).convert("RGB")
            im = ImageOps.fit(im, (size, size), Image.Resampling.LANCZOS)
            arr = (np.asarray(im, dtype=np.float32) / 127.5) - 1.0
            samples.append(np.transpose(arr, (2, 0, 1))[None, ...])
    return samples


def _export_onnx_fallback(
    cpu_model: Any, sample: Any, out_tflite: Path, err: Exception
) -> Dict[str, Any]:
    """Export static ONNX when litert_torch is unavailable."""
    import torch
    onnx_path = out_tflite.with_suffix(".onnx")
    torch.onnx.export(
        cpu_model, sample, str(onnx_path),
        input_names=["image"], output_names=["styled"], opset_version=18,
    )
    return {
        "status": "onnx_fallback", "litert_error": str(err)[:180],
        "path": str(onnx_path), "bytes": onnx_path.stat().st_size,
    }


def export_fp32_litert(
    model: Any, out_tflite: Path, img_size: int = 512
) -> Dict[str, Any]:
    """Export a merged float32 PyTorch generator to static-shape .tflite."""
    import torch
    out_tflite.parent.mkdir(parents=True, exist_ok=True)
    cpu_model = model.to("cpu").eval()
    sample = (torch.zeros(1, 3, img_size, img_size, dtype=torch.float32),)
    try:
        import litert_torch
        litert_torch.convert(cpu_model, sample).export(str(out_tflite))
        return {"status": "ok", "backend": "litert_torch",
                "path": str(out_tflite), "bytes": out_tflite.stat().st_size}
    except Exception as exc:
        return _export_onnx_fallback(cpu_model, sample, out_tflite, exc)


def _quantize_fp16(fp32_path: Path, out_path: Path) -> Dict[str, Any]:
    """Quantize a float32 .tflite model to dynamic W8/AFP32 via litert_quantizer."""
    try:
        from litert_quantizer import Quantizer, recipe
        qt = Quantizer(str(fp32_path))
        qt.load_quantization_recipe(recipe.dynamic_wi8_afp32())
        qt.quantize().export_model(str(out_path), overwrite=True)
        return {"status": "ok", "path": str(out_path),
                "bytes": out_path.stat().st_size}
    except Exception as exc:
        return {"status": "skipped", "error": str(exc)[:180]}


def _quantize_fp16_direct(fp32_path: Path, out_path: Path) -> Dict[str, Any]:
    """Try FP16 recipe in litert_quantizer with fallback to weight-only W8."""
    try:
        import litert_quantizer as lq
        qt = lq.Quantizer(str(fp32_path))
        rec_fn = getattr(lq.recipe, "fp16", None)
        if rec_fn is not None:
            qt.load_quantization_recipe(rec_fn())
            qt.quantize().export_model(str(out_path), overwrite=True)
            return {"status": "ok", "mode": "fp16", "path": str(out_path),
                    "bytes": out_path.stat().st_size}
        return _quantize_fp16(fp32_path, out_path)
    except Exception as exc:
        return {"status": "skipped", "error": str(exc)[:180]}


def _signature_input_key(fp32_path: Path) -> tuple[str, str]:
    """Return (signature_key, input_key) from a LiteRT flatbuffer."""
    try:
        from ai_edge_litert.interpreter import Interpreter
        sigs = Interpreter(model_path=str(fp32_path)).get_signature_list()
        sig_key = "serving_default" if "serving_default" in sigs else next(iter(sigs))
        return sig_key, sigs[sig_key]["inputs"][0]
    except Exception:
        return "serving_default", "args_0"


def build_calibration_payload(
    sig_key: str, input_key: str, calib_samples: Sequence[Any]
) -> Dict[str, List[Dict[str, Any]]]:
    """Build the {signature_key: [{input_key: tensor}, ...]} calibration dict."""
    return {sig_key: [{input_key: x} for x in calib_samples]}


def _quantize_int8(
    fp32_path: Path, out_path: Path, calib_samples: Sequence[Any]
) -> Dict[str, Any]:
    """Static INT8 quantization using representative calibration photos."""
    if not calib_samples:
        return {"status": "skipped", "error": "no calibration samples"}
    try:
        import litert_quantizer as lq
        qt = lq.Quantizer(str(fp32_path))
        qt.load_quantization_recipe(lq.recipe.static_wi8_ai8())
        sig_key, in_key = _signature_input_key(fp32_path)
        calib_res = qt.calibrate(build_calibration_payload(sig_key, in_key, calib_samples))
        qt.quantize(calib_res).export_model(str(out_path), overwrite=True)
        return {"status": "ok", "mode": "static_int8", "path": str(out_path),
                "bytes": out_path.stat().st_size}
    except Exception as exc:
        return {"status": "skipped", "error": str(exc)[:180]}


def export_all_formats(
    model: Any, name: str, out_dir: Path,
    calib_samples: Sequence[Any], img_size: int = 512,
) -> Dict[str, Any]:
    """Export FP32 LiteRT (or ONNX fallback) plus FP16 and INT8 quantized."""
    fp32_path = out_dir / "weights" / "litert" / f"{name}_fp32.tflite"
    fp16_path = out_dir / "weights" / "quantized" / f"{name}_fp16.tflite"
    int8_path = out_dir / "weights" / "quantized" / f"{name}_int8.tflite"
    fp16_path.parent.mkdir(parents=True, exist_ok=True)
    fp32_res = export_fp32_litert(model, fp32_path, img_size=img_size)
    if fp32_res["status"] != "ok":
        return {"fp32": fp32_res, "fp16": {"status": "skipped"},
                "int8": {"status": "skipped"}}
    fp16_res = _quantize_fp16_direct(fp32_path, fp16_path)
    int8_res = _quantize_int8(fp32_path, int8_path, calib_samples)
    return {"fp32": fp32_res, "fp16": fp16_res, "int8": int8_res}
