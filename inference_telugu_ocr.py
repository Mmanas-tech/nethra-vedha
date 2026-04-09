import argparse
import inspect
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

def _configure_windows_dll_paths() -> None:
    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return

    candidates = [
        Path(sys.prefix) / "Lib" / "site-packages" / "nvidia" / "cudnn" / "bin",
        Path(sys.prefix) / "Lib" / "site-packages" / "nvidia" / "cublas" / "bin",
        Path(sys.prefix) / "Lib" / "site-packages" / "nvidia" / "cuda_nvrtc" / "bin",
    ]

    existing = [str(dll_dir) for dll_dir in candidates if dll_dir.exists() and dll_dir.is_dir()]

    for dll_dir in existing:
        os.add_dll_directory(dll_dir)

    if existing:
        os.environ["PATH"] = ";".join(existing + [os.environ.get("PATH", "")])


_configure_windows_dll_paths()

import paddle
from paddleocr import PaddleOCR


def _set_runtime_device(use_gpu: bool) -> None:
    if not use_gpu:
        paddle.set_device("cpu")
        return

    if not paddle.is_compiled_with_cuda():
        raise RuntimeError("Installed PaddlePaddle is not CUDA-enabled.")

    try:
        gpu_count = paddle.device.cuda.device_count()
    except Exception:
        gpu_count = None

    if gpu_count == 0:
        raise RuntimeError("No CUDA GPU was detected by PaddlePaddle.")

    try:
        paddle.set_device("gpu:0")
    except Exception as exc:
        raise RuntimeError(f"Could not select GPU device gpu:0: {exc}") from exc


def _build_ocr(use_gpu: bool) -> PaddleOCR:
    _set_runtime_device(use_gpu)

    signature = inspect.signature(PaddleOCR.__init__)
    param_names = set(signature.parameters.keys())

    kwargs = {"lang": "te"}
    if "use_textline_orientation" in param_names:
        kwargs["use_textline_orientation"] = True
    elif "use_angle_cls" in param_names:
        kwargs["use_angle_cls"] = True

    return PaddleOCR(**kwargs)


def _run_ocr_engine(ocr: PaddleOCR, image_path: Path) -> Any:
    if hasattr(ocr, "ocr"):
        return ocr.ocr(str(image_path), cls=True)
    if hasattr(ocr, "predict"):
        return ocr.predict(str(image_path))
    raise RuntimeError("Installed PaddleOCR object has neither 'ocr' nor 'predict' method.")


def _prepare_single_line_image(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Could not load image for preprocessing: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    upscaled = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    denoised = cv2.bilateralFilter(upscaled, 7, 45, 45)
    _, binary = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)


def _run_ocr_single_line(ocr: PaddleOCR, image_path: Path) -> Any:
    processed = _prepare_single_line_image(image_path)
    if hasattr(ocr, "ocr"):
        return ocr.ocr(processed, det=False, rec=True, cls=False)
    if hasattr(ocr, "predict"):
        return ocr.predict(processed)
    raise RuntimeError("Installed PaddleOCR object has neither 'ocr' nor 'predict' method.")


def _extract_lines(result: Any):
    lines = []
    if not result:
        return lines

    # Recognition-only output format:
    # [[("text", confidence)], ...]
    if (
        isinstance(result, list)
        and result
        and isinstance(result[0], list)
        and result[0]
        and isinstance(result[0][0], tuple)
        and len(result[0][0]) >= 2
    ):
        for row in result:
            for item in row:
                text = str(item[0]).strip()
                if not text:
                    continue
                lines.append((text, float(item[1])))
        return lines

    # Newer outputs can be list[dict] with rec_texts/rec_scores.
    if isinstance(result, list) and result and isinstance(result[0], dict):
        for page in result:
            rec_texts = page.get("rec_texts") or []
            rec_scores = page.get("rec_scores") or []
            for idx, text in enumerate(rec_texts):
                score = rec_scores[idx] if idx < len(rec_scores) else 0.0
                lines.append((text, float(score)))
        return lines

    # Legacy output format:
    # [ [ [ [x1,y1],...[x4,y4] ], (text, confidence) ], ... ]
    for page in result:
        if not page:
            continue
        for item in page:
            if len(item) < 2:
                continue
            text_info = item[1]
            if not text_info or len(text_info) < 2:
                continue
            text, confidence = text_info[0], text_info[1]
            lines.append((text, confidence))

    return lines


def run_ocr(image_path: Path, use_gpu: bool = True, single_line: bool = False):
    if not image_path.exists() or not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    ocr = _build_ocr(use_gpu=use_gpu)
    if single_line:
        result = _run_ocr_single_line(ocr, image_path)
    else:
        result = _run_ocr_engine(ocr, image_path)
    return _extract_lines(result)


def main():
    parser = argparse.ArgumentParser(
        description="Run PaddleOCR transcription for Telugu on a JPG image."
    )
    parser.add_argument("image", type=Path, help="Path to input image (.jpg/.jpeg/.png)")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save plain-text transcription",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU inference (GPU is used by default)",
    )
    parser.add_argument(
        "--strict-gpu",
        action="store_true",
        help="Fail instead of falling back to CPU when GPU inference is unavailable",
    )
    parser.add_argument(
        "--single-line",
        action="store_true",
        help="Use recognition-only mode for a single handwritten text line image",
    )

    args = parser.parse_args()
    use_gpu = not args.cpu

    try:
        lines = run_ocr(args.image, use_gpu=use_gpu, single_line=args.single_line)
    except Exception as exc:
        if use_gpu and not args.strict_gpu:
            print(
                "GPU inference unavailable, falling back to CPU. "
                f"Details: {exc}",
                file=sys.stderr,
            )
            try:
                lines = run_ocr(args.image, use_gpu=False, single_line=args.single_line)
            except Exception as fallback_exc:
                print(f"OCR failed on CPU fallback: {fallback_exc}", file=sys.stderr)
                sys.exit(1)
        else:
            mode = "GPU" if use_gpu else "CPU"
            print(f"OCR failed in {mode} mode: {exc}", file=sys.stderr)
            sys.exit(1)

    if not lines:
        print("No text detected.")
        if args.output is not None:
            args.output.write_text("", encoding="utf-8")
        return

    transcription = "\n".join([text for text, _ in lines])

    print("=== Telugu Transcription ===")
    print(transcription)
    print("\n=== Per-line Confidence ===")
    for idx, (text, conf) in enumerate(lines, start=1):
        print(f"{idx:03d}. {conf:.4f} | {text}")

    if args.output is not None:
        args.output.write_text(transcription, encoding="utf-8")
        print(f"\nSaved transcription to: {args.output}")


if __name__ == "__main__":
    main()
