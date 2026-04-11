import argparse
import inspect
import json
import os
import re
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


def _slugify_stem(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")
    return slug or "image"


def _resolve_output_path(path: Path | None, default_dir: Path, default_name: str) -> Path:
    if path is None:
        target = default_dir / default_name
    elif path.is_absolute():
        target = path
    elif str(path.parent) == ".":
        target = default_dir / path.name
    else:
        target = path

    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def _count_text_bands(binary_inv: np.ndarray) -> int:
    # Count horizontal text bands from an inverted binary mask.
    horizontal = np.sum(binary_inv > 0, axis=1).astype(np.float32)
    if horizontal.size == 0:
        return 0

    kernel = np.ones(15, dtype=np.float32) / 15.0
    smooth = np.convolve(horizontal, kernel, mode="same")
    threshold = max(2.0, float(np.max(smooth)) * 0.12)
    active = smooth > threshold

    bands = 0
    run = 0
    for v in active:
        if v:
            run += 1
        else:
            if run >= 3:
                bands += 1
            run = 0
    if run >= 3:
        bands += 1
    return bands


def _auto_select_mode(image_path: Path) -> str:
    image = cv2.imread(str(image_path))
    if image is None:
        return "manuscript"

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, binary_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    h, w = gray.shape[:2]
    aspect = float(w) / max(1.0, float(h))
    ink_ratio = float(np.count_nonzero(binary_inv)) / max(1.0, float(h * w))
    bands = _count_text_bands(binary_inv)

    if aspect >= 5.0 and bands <= 3 and ink_ratio < 0.40:
        return "single-line"
    return "manuscript"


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


def _build_ocr_with_detection_tuning(
    use_gpu: bool,
    manuscript: bool,
    det_limit_side_len: int | None,
    det_db_box_thresh: float | None,
    det_db_thresh: float | None,
    det_db_unclip_ratio: float | None,
) -> PaddleOCR:
    _set_runtime_device(use_gpu)

    signature = inspect.signature(PaddleOCR.__init__)
    param_names = set(signature.parameters.keys())

    kwargs: dict[str, Any] = {"lang": "te"}
    if "use_textline_orientation" in param_names:
        kwargs["use_textline_orientation"] = True
    elif "use_angle_cls" in param_names:
        kwargs["use_angle_cls"] = True

    tuned_det_limit_side_len = det_limit_side_len
    tuned_box_thresh = det_db_box_thresh
    tuned_db_thresh = det_db_thresh
    tuned_unclip_ratio = det_db_unclip_ratio

    if manuscript:
        if tuned_det_limit_side_len is None:
            tuned_det_limit_side_len = 2560
        if tuned_box_thresh is None:
            tuned_box_thresh = 0.35
        if tuned_db_thresh is None:
            tuned_db_thresh = 0.20
        if tuned_unclip_ratio is None:
            tuned_unclip_ratio = 1.8

    if tuned_det_limit_side_len is not None:
        kwargs["det_limit_side_len"] = tuned_det_limit_side_len
    if tuned_box_thresh is not None:
        kwargs["det_db_box_thresh"] = tuned_box_thresh
    if tuned_db_thresh is not None:
        kwargs["det_db_thresh"] = tuned_db_thresh
    if tuned_unclip_ratio is not None:
        kwargs["det_db_unclip_ratio"] = tuned_unclip_ratio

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


def _prepare_debug_preview_image(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Could not load image for preprocessing: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    upscaled = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    denoised = cv2.bilateralFilter(upscaled, 5, 35, 35)
    binary = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )
    return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)


def _save_preprocessed_image(
    image: np.ndarray, source_path: Path, output_path: Path | None = None
) -> Path:
    target = output_path or Path.cwd() / f"{source_path.stem}_preprocessed.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(target), image)
    if not ok:
        raise RuntimeError(f"Failed to write preprocessed image: {target}")
    return target


def _run_ocr_single_line(ocr: PaddleOCR, image_path: Path) -> Any:
    processed = _prepare_single_line_image(image_path)
    if hasattr(ocr, "ocr"):
        return ocr.ocr(processed, det=False, rec=True, cls=False)
    if hasattr(ocr, "predict"):
        return ocr.predict(processed)
    raise RuntimeError("Installed PaddleOCR object has neither 'ocr' nor 'predict' method.")


def _to_bbox(points: list[list[float]]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _poly_from_bbox(x1: float, y1: float, x2: float, y2: float) -> list[list[float]]:
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def _extract_tokens(result: Any) -> list[dict[str, Any]]:
    tokens: list[dict[str, Any]] = []
    if not result:
        return tokens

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
                tokens.append(
                    {
                        "text": text,
                        "confidence": float(item[1]),
                        "box": None,
                    }
                )
        return tokens

    # Newer outputs can be list[dict] with rec_texts/rec_scores and optional rec_polys.
    if isinstance(result, list) and result and isinstance(result[0], dict):
        for page in result:
            rec_texts = page.get("rec_texts") or []
            rec_scores = page.get("rec_scores") or []
            rec_polys = page.get("rec_polys") or page.get("dt_polys") or []
            for idx, text in enumerate(rec_texts):
                txt = str(text).strip()
                if not txt:
                    continue
                score = float(rec_scores[idx]) if idx < len(rec_scores) else 0.0
                poly = rec_polys[idx] if idx < len(rec_polys) else None
                box = None
                if poly is not None:
                    box = [[float(p[0]), float(p[1])] for p in poly]
                tokens.append(
                    {
                        "text": txt,
                        "confidence": score,
                        "box": box,
                    }
                )
        return tokens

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
            text = str(text_info[0]).strip()
            if not text:
                continue
            confidence = float(text_info[1])
            box = item[0] if item[0] else None
            if box is not None:
                box = [[float(p[0]), float(p[1])] for p in box]
            tokens.append(
                {
                    "text": text,
                    "confidence": confidence,
                    "box": box,
                }
            )

    return tokens


def _assign_fallback_boxes(tokens: list[dict[str, Any]]) -> None:
    total = len(tokens)
    if total == 0:
        return
    for idx, token in enumerate(tokens):
        if token.get("box") is None:
            y1 = float(idx * 10)
            y2 = y1 + 9.0
            token["box"] = _poly_from_bbox(0.0, y1, 1000.0, y2)


def _cluster_tokens_into_lines(tokens: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not tokens:
        return []

    _assign_fallback_boxes(tokens)

    enriched = []
    for token in tokens:
        box = token["box"]
        x1, y1, x2, y2 = _to_bbox(box)
        enriched.append(
            {
                **token,
                "bbox": (x1, y1, x2, y2),
                "cx": (x1 + x2) / 2.0,
                "cy": (y1 + y2) / 2.0,
                "h": max(1.0, y2 - y1),
            }
        )

    enriched.sort(key=lambda t: (t["cy"], t["cx"]))

    lines: list[dict[str, Any]] = []
    for token in enriched:
        best_idx = -1
        best_dist = float("inf")
        for idx, line in enumerate(lines):
            y_tolerance = max(10.0, min(line["avg_h"], token["h"]) * 0.7)
            dist = abs(token["cy"] - line["avg_cy"])
            if dist <= y_tolerance and dist < best_dist:
                best_idx = idx
                best_dist = dist

        if best_idx == -1:
            lines.append(
                {
                    "tokens": [token],
                    "avg_cy": token["cy"],
                    "avg_h": token["h"],
                }
            )
        else:
            line = lines[best_idx]
            line["tokens"].append(token)
            count = len(line["tokens"])
            line["avg_cy"] = ((line["avg_cy"] * (count - 1)) + token["cy"]) / count
            line["avg_h"] = ((line["avg_h"] * (count - 1)) + token["h"]) / count

    lines.sort(key=lambda l: l["avg_cy"])

    line_items: list[dict[str, Any]] = []
    for line_idx, line in enumerate(lines, start=1):
        line_tokens = sorted(line["tokens"], key=lambda t: t["bbox"][0])
        line_text = " ".join([t["text"] for t in line_tokens])
        avg_conf = sum(t["confidence"] for t in line_tokens) / max(1, len(line_tokens))
        line_items.append(
            {
                "line_index": line_idx,
                "text": line_text,
                "confidence": float(avg_conf),
                "tokens": [
                    {
                        "text": t["text"],
                        "confidence": float(t["confidence"]),
                        "box": t["box"],
                    }
                    for t in line_tokens
                ],
            }
        )

    return line_items


def _save_line_overlay(
    image_path: Path,
    lines: list[dict[str, Any]],
    output_path: Path | None = None,
) -> Path:
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Could not load image for overlay: {image_path}")

    h, w = image.shape[:2]
    base_thickness = max(2, int(round(min(h, w) / 500)))
    outline_thickness = base_thickness + 2
    font_scale = max(0.5, min(h, w) / 1300.0)
    font_thickness = max(1, base_thickness)

    for line in lines:
        line_idx = line["line_index"]
        for token in line["tokens"]:
            box = token.get("box")
            if not box:
                continue
            pts = np.array([[int(p[0]), int(p[1])] for p in box], dtype=np.int32).reshape((-1, 1, 2))
            # Draw a dark stroke under the green line so boxes stay visible on bright backgrounds.
            cv2.polylines(image, [pts], isClosed=True, color=(0, 0, 0), thickness=outline_thickness)
            cv2.polylines(image, [pts], isClosed=True, color=(0, 255, 0), thickness=base_thickness)

            x_anchor = int(min(p[0] for p in box))
            y_anchor = int(min(p[1] for p in box)) - 4
            label = str(line_idx)
            (label_w, label_h), baseline = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                font_thickness,
            )
            text_x = x_anchor
            text_y = max(label_h + 2, y_anchor)

            # Solid backdrop behind text improves readability against manuscript texture.
            cv2.rectangle(
                image,
                (text_x - 2, text_y - label_h - 2),
                (text_x + label_w + 2, text_y + baseline + 2),
                (0, 0, 0),
                thickness=-1,
            )
            cv2.putText(
                image,
                label,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 255, 255),
                font_thickness,
                cv2.LINE_AA,
            )

    target = output_path or Path.cwd() / f"{image_path.stem}_line_overlay.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(target), image)
    if not ok:
        raise RuntimeError(f"Failed to write line overlay image: {target}")
    return target


def _save_json_output(
    json_path: Path,
    image_path: Path,
    mode: str,
    lines: list[dict[str, Any]],
) -> None:
    payload = {
        "image": str(image_path),
        "mode": mode,
        "line_count": len(lines),
        "lines": lines,
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def run_ocr(
    image_path: Path,
    use_gpu: bool = True,
    single_line: bool = False,
    manuscript: bool = False,
    save_preprocessed: bool = False,
    preprocessed_output: Path | None = None,
    det_limit_side_len: int | None = None,
    det_db_box_thresh: float | None = None,
    det_db_thresh: float | None = None,
    det_db_unclip_ratio: float | None = None,
):
    if not image_path.exists() or not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    ocr = _build_ocr_with_detection_tuning(
        use_gpu=use_gpu,
        manuscript=manuscript,
        det_limit_side_len=det_limit_side_len,
        det_db_box_thresh=det_db_box_thresh,
        det_db_thresh=det_db_thresh,
        det_db_unclip_ratio=det_db_unclip_ratio,
    )
    saved_preprocessed_path = None
    mode = "single-line" if single_line else ("manuscript" if manuscript else "default")

    if single_line:
        preprocessed = _prepare_single_line_image(image_path)
        if save_preprocessed:
            saved_preprocessed_path = _save_preprocessed_image(
                preprocessed,
                image_path,
                preprocessed_output,
            )
        if hasattr(ocr, "ocr"):
            result = ocr.ocr(preprocessed, det=False, rec=True, cls=False)
        elif hasattr(ocr, "predict"):
            result = ocr.predict(preprocessed)
        else:
            raise RuntimeError(
                "Installed PaddleOCR object has neither 'ocr' nor 'predict' method."
            )
    else:
        if save_preprocessed:
            debug_preview = _prepare_debug_preview_image(image_path)
            saved_preprocessed_path = _save_preprocessed_image(
                debug_preview,
                image_path,
                preprocessed_output,
            )
        result = _run_ocr_engine(ocr, image_path)

    tokens = _extract_tokens(result)
    lines = _cluster_tokens_into_lines(tokens)
    return lines, saved_preprocessed_path, mode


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
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Base directory for generated outputs (transcripts/json/overlays/preprocessed)",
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
    parser.add_argument(
        "--manuscript",
        action="store_true",
        help="Enable manuscript-oriented detection tuning for dense handwritten pages",
    )
    parser.add_argument(
        "--disable-auto-mode",
        action="store_true",
        help="Disable automatic mode selection when no explicit mode is provided",
    )
    parser.add_argument(
        "--save-preprocessed",
        action="store_true",
        help="Save the preprocessed debug image used or previewed before OCR",
    )
    parser.add_argument(
        "--preprocessed-output",
        type=Path,
        default=None,
        help="Optional path for saved preprocessed image (defaults to <stem>_preprocessed.png)",
    )
    parser.add_argument(
        "--det-limit-side-len",
        type=int,
        default=None,
        help="Override detection resize long-side limit (example: 2560 for manuscript pages)",
    )
    parser.add_argument(
        "--det-db-box-thresh",
        type=float,
        default=None,
        help="Override DB detector box threshold",
    )
    parser.add_argument(
        "--det-db-thresh",
        type=float,
        default=None,
        help="Override DB detector binarization threshold",
    )
    parser.add_argument(
        "--det-db-unclip-ratio",
        type=float,
        default=None,
        help="Override DB detector unclip ratio",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        default=None,
        help="Optional path to save structured line-wise OCR JSON",
    )
    parser.add_argument(
        "--save-overlay",
        action="store_true",
        help="Save image with detected token boxes annotated by clustered line index",
    )
    parser.add_argument(
        "--overlay-output",
        type=Path,
        default=None,
        help="Optional path for line overlay image (defaults to <stem>_line_overlay.png)",
    )

    args = parser.parse_args()
    if args.single_line and args.manuscript:
        print("Choose either --single-line or --manuscript, not both.", file=sys.stderr)
        sys.exit(2)

    selected_single_line = args.single_line
    selected_manuscript = args.manuscript

    if not selected_single_line and not selected_manuscript and not args.disable_auto_mode:
        auto_mode = _auto_select_mode(args.image)
        if auto_mode == "single-line":
            selected_single_line = True
        else:
            selected_manuscript = True
        print(f"Auto-selected OCR mode: {auto_mode}")

    mode_label = (
        "single_line"
        if selected_single_line
        else ("manuscript" if selected_manuscript else "default")
    )
    image_stem = _slugify_stem(args.image.stem)

    transcripts_dir = args.output_dir / "transcripts"
    json_dir = args.output_dir / "json"
    overlays_dir = args.output_dir / "overlays"
    preprocessed_dir = args.output_dir / "preprocessed"

    output_path = _resolve_output_path(
        args.output,
        transcripts_dir,
        f"{image_stem}_{mode_label}.txt",
    )
    json_output_path = None
    if args.json_output is not None:
        json_output_path = _resolve_output_path(
            args.json_output,
            json_dir,
            f"{image_stem}_{mode_label}.json",
        )

    overlay_output_path = None
    if args.save_overlay:
        overlay_output_path = _resolve_output_path(
            args.overlay_output,
            overlays_dir,
            f"{image_stem}_{mode_label}_line_overlay.png",
        )

    preprocessed_output_path = None
    if args.save_preprocessed:
        preprocessed_output_path = _resolve_output_path(
            args.preprocessed_output,
            preprocessed_dir,
            f"{image_stem}_{mode_label}_preprocessed.png",
        )

    use_gpu = not args.cpu

    try:
        lines, saved_preprocessed_path, mode = run_ocr(
            args.image,
            use_gpu=use_gpu,
            single_line=selected_single_line,
            manuscript=selected_manuscript,
            save_preprocessed=args.save_preprocessed,
            preprocessed_output=preprocessed_output_path,
            det_limit_side_len=args.det_limit_side_len,
            det_db_box_thresh=args.det_db_box_thresh,
            det_db_thresh=args.det_db_thresh,
            det_db_unclip_ratio=args.det_db_unclip_ratio,
        )
    except Exception as exc:
        if use_gpu and not args.strict_gpu:
            print(
                "GPU inference unavailable, falling back to CPU. "
                f"Details: {exc}",
                file=sys.stderr,
            )
            try:
                lines, saved_preprocessed_path, mode = run_ocr(
                    args.image,
                    use_gpu=False,
                    single_line=selected_single_line,
                    manuscript=selected_manuscript,
                    save_preprocessed=args.save_preprocessed,
                    preprocessed_output=preprocessed_output_path,
                    det_limit_side_len=args.det_limit_side_len,
                    det_db_box_thresh=args.det_db_box_thresh,
                    det_db_thresh=args.det_db_thresh,
                    det_db_unclip_ratio=args.det_db_unclip_ratio,
                )
            except Exception as fallback_exc:
                print(f"OCR failed on CPU fallback: {fallback_exc}", file=sys.stderr)
                sys.exit(1)
        else:
            mode = "GPU" if use_gpu else "CPU"
            print(f"OCR failed in {mode} mode: {exc}", file=sys.stderr)
            sys.exit(1)

    if not lines:
        print("No text detected.")
        output_path.write_text("", encoding="utf-8")
        print(f"Saved empty transcription to: {output_path}")
        return

    transcription = "\n".join([line["text"] for line in lines])

    print("=== Telugu Transcription ===")
    print(transcription)
    print("\n=== Per-line Confidence ===")
    for line in lines:
        print(f"{line['line_index']:03d}. {line['confidence']:.4f} | {line['text']}")

    output_path.write_text(transcription, encoding="utf-8")
    print(f"\nSaved transcription to: {output_path}")

    if json_output_path is not None:
        _save_json_output(json_output_path, args.image, mode, lines)
        print(f"Saved structured OCR JSON to: {json_output_path}")

    if args.save_overlay:
        overlay_path = _save_line_overlay(args.image, lines, overlay_output_path)
        print(f"Saved line overlay image to: {overlay_path}")

    if saved_preprocessed_path is not None:
        print(f"Saved preprocessed image to: {saved_preprocessed_path}")


if __name__ == "__main__":
    main()
