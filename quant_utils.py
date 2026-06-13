import os
import re
import warnings
import ctypes
from pathlib import Path


_LIGHT_QUANT_HINTS: tuple[tuple[str, int], ...] = (
    ("tq2_0", 320),
    ("tq1_0", 300),
    ("turboquant", 500),
    ("iq1", 250),
    ("iq2", 240),
    ("iq3", 220),
    ("iq4", 200),
    ("q2_k", 190),
    ("q3_k", 170),
    ("q4_k_m", 155),
    ("q4_k_s", 145),
    ("q4_0", 130),
    ("q4_1", 120),
    ("q5_k_m", 90),
    ("q5_k_s", 80),
)

_HEAVY_QUANT_HINTS: tuple[str, ...] = (
    "q8",
    "f16",
    "fp16",
    "bf16",
    "f32",
    "fp32",
)

_TURBOQUANT_MARKER = "_turboquant_dynamic_int8"
_QUANT_BITS_RE = re.compile(r"(?:^|[^a-z0-9])(iq|tq|q)([1-9])(?:[^a-z0-9]|$)")


def _safe_size(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def _extract_quant_bits(name: str) -> float | None:
    bits: list[float] = []
    for kind, digit in _QUANT_BITS_RE.findall(name):
        value = float(digit)
        if kind == "iq":
            value -= 0.25
        elif kind == "tq":
            value -= 0.10
        bits.append(value)
    return min(bits) if bits else None


def _turboquant_sort_key(path: str) -> tuple[int, int, str]:
    name = Path(path).name.lower()
    score = 0

    for token, weight in _LIGHT_QUANT_HINTS:
        if token in name:
            score += weight

    if "qwen" in name:
        score += 15

    bits = _extract_quant_bits(name)
    if bits is not None:
        # Lower bit-width gets higher score (better for low-resource devices).
        score += int((9.0 - bits) * 40)

    for token in _HEAVY_QUANT_HINTS:
        if token in name:
            score -= 320
    if bits is not None and bits >= 8:
        score -= 320

    # Sort by best quant score first, then smaller model size.
    return (-score, _safe_size(path), name)


def pick_preferred_gguf(gguf_files: list[str], turboquant_enabled: bool) -> str | None:
    if not gguf_files:
        return None

    files = sorted(gguf_files)
    if turboquant_enabled:
        return sorted(files, key=_turboquant_sort_key)[0]

    q4_files = [f for f in files if "q4_k_m" in Path(f).name.lower()]
    return q4_files[0] if q4_files else files[0]


def is_heavy_gguf(path: str) -> bool:
    name = Path(path).name.lower()
    if any(token in name for token in _HEAVY_QUANT_HINTS):
        return True
    bits = _extract_quant_bits(name)
    return bits is not None and bits >= 8


def _is_turboquant_name(name: str) -> bool:
    lowered = name.lower()
    return "turboquant" in lowered or "tq1_0" in lowered or "tq2_0" in lowered


def _is_plausible_quantized_size(src: Path, dst: Path) -> bool:
    """
    Guard against broken/incomplete quantization outputs.
    TurboQuant outputs should still be in GiB range for 30B+ models.
    """
    try:
        src_size = src.stat().st_size
        dst_size = dst.stat().st_size
    except OSError:
        return False

    # At least 256 MiB and at least ~3% of source size.
    # This filters out clearly truncated files (e.g. a few MB).
    min_expected = max(256 * 1024 * 1024, int(src_size * 0.03))
    return dst_size >= min_expected


def _can_load_gguf_header(path: Path) -> bool:
    try:
        from llama_cpp import Llama
    except Exception:
        return False

    try:
        model = Llama(
            model_path=str(path),
            n_ctx=64,
            n_gpu_layers=0,
            vocab_only=True,
            verbose=False,
        )
        del model
        return True
    except Exception:
        return False


def ensure_turboquant_gguf(model_path: str, prefer: str = "tq2_0") -> tuple[str, str]:
    """
    One-time GGUF requantization to TurboQuant format.
    Returns (resolved_path, message). On failure returns original path with warning.
    """
    src = Path(model_path)
    if not src.exists():
        return model_path, f"[TurboQuant] source GGUF not found: {model_path}"

    if _is_turboquant_name(src.name):
        return model_path, f"[TurboQuant] already using TurboQuant GGUF: {src.name}"

    prefer_norm = prefer.strip().lower()
    if prefer_norm not in {"tq1_0", "tq2_0"}:
        prefer_norm = "tq2_0"

    dst = src.with_name(f"{src.stem}.{prefer_norm}.turboquant.gguf")
    fail_marker = src.with_name(f"{src.stem}.{prefer_norm}.turboquant.failed")

    if fail_marker.exists():
        try:
            if fail_marker.stat().st_mtime >= src.stat().st_mtime:
                return model_path, (
                    f"[TurboQuant] skipped: previous attempt marked unsupported for this model ({prefer_norm}). "
                    "Using original model."
                )
        except OSError:
            pass

    def _mark_failed(reason: str) -> None:
        try:
            fail_marker.write_text(reason, encoding="utf-8")
        except OSError:
            pass

    def _clear_failed_marker() -> None:
        if fail_marker.exists():
            try:
                fail_marker.unlink()
            except OSError:
                pass

    if dst.exists() and dst.stat().st_size > 0:
        if _is_plausible_quantized_size(src, dst) and _can_load_gguf_header(dst):
            _clear_failed_marker()
            return str(dst), f"[TurboQuant] using cached requantized model: {dst.name}"
        try:
            dst.unlink()
        except OSError:
            pass
        _mark_failed("cached requantized file failed validation")
        return model_path, (
            f"[TurboQuant] cached requantized file looks invalid ({dst.name}); "
            "using original model."
        )

    try:
        from llama_cpp import llama_cpp as lcpp
    except Exception as exc:
        return model_path, f"[TurboQuant] llama_cpp backend unavailable for requantization: {exc}"

    if not hasattr(lcpp, "llama_model_quantize") or not hasattr(lcpp, "llama_model_quantize_default_params"):
        _mark_failed("quantization API is unavailable in current llama_cpp build")
        return model_path, "[TurboQuant] current llama_cpp build has no quantization API."

    ftype_name = "LLAMA_FTYPE_MOSTLY_TQ2_0" if prefer_norm == "tq2_0" else "LLAMA_FTYPE_MOSTLY_TQ1_0"
    if not hasattr(lcpp, ftype_name):
        _mark_failed(f"{ftype_name} is not supported by current llama_cpp build")
        return model_path, f"[TurboQuant] {ftype_name} is not supported by this llama_cpp build."

    try:
        params = lcpp.llama_model_quantize_default_params()
        params.ftype = int(getattr(lcpp, ftype_name))
        params.nthread = max(1, (os.cpu_count() or 1) - 1)
        params.allow_requantize = True
        params.only_copy = False

        status = int(
            lcpp.llama_model_quantize(
                str(src).encode("utf-8"),
                str(dst).encode("utf-8"),
                ctypes.byref(params),
            )
        )
        if status != 0:
            if dst.exists():
                try:
                    dst.unlink()
                except OSError:
                    pass
            _mark_failed(f"llama_model_quantize returned status={status}")
            return model_path, f"[TurboQuant] quantization failed with status={status}; using original model."

        if not _is_plausible_quantized_size(src, dst):
            try:
                dst.unlink()
            except OSError:
                pass
            _mark_failed("quantized output size failed sanity check")
            return model_path, (
                "[TurboQuant] quantization produced implausibly small output "
                "(likely incomplete/unsupported); using original model."
            )
        if not _can_load_gguf_header(dst):
            try:
                dst.unlink()
            except OSError:
                pass
            _mark_failed("quantized output failed validation load")
            return model_path, (
                "[TurboQuant] quantized GGUF failed validation load "
                "(likely unsupported for this model); using original model."
            )
    except Exception as exc:
        if dst.exists():
            try:
                dst.unlink()
            except OSError:
                pass
        _mark_failed(f"quantization exception: {exc}")
        return model_path, f"[TurboQuant] quantization exception: {exc}; using original model."

    _clear_failed_marker()
    return str(dst), f"[TurboQuant] created TurboQuant model: {dst.name}"


def is_turboquantized_model(model) -> bool:
    return bool(getattr(model, _TURBOQUANT_MARKER, False))


def apply_minigpt_turboquant(model) -> tuple[object, str]:
    try:
        import torch
    except Exception as exc:  # pragma: no cover - optional dependency behavior
        return model, f"[TurboQuant] torch import failed: {exc}"

    # Prefer modern torchao API when available.
    try:
        from torchao.quantization import int8_dynamic_activation_int8_weight, quantize_  # type: ignore

        quantize_(model, int8_dynamic_activation_int8_weight())
        setattr(model, _TURBOQUANT_MARKER, True)
        return model, "[TurboQuant] MiniGPT switched to dynamic int8 quantization (torchao)."
    except Exception:
        pass

    quantize_dynamic = None
    try:
        from torch.ao.quantization import quantize_dynamic as ao_quantize_dynamic  # type: ignore

        quantize_dynamic = ao_quantize_dynamic
    except Exception:
        quantize_dynamic = getattr(getattr(torch, "quantization", None), "quantize_dynamic", None)

    if quantize_dynamic is None:
        return model, "[TurboQuant] no supported dynamic quantization API found (torchao/torch.ao/torch.quantization)."

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=DeprecationWarning,
                module=r"torch(\.|$)",
            )
            quantized = quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
        setattr(quantized, _TURBOQUANT_MARKER, True)
        return quantized, "[TurboQuant] MiniGPT switched to dynamic int8 quantization (legacy torch API)."
    except Exception as exc:
        return model, f"[TurboQuant] dynamic quantization failed: {exc}"
