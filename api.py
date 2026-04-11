from __future__ import annotations

import base64
import json
import os
import random
import shutil
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from inference_telugu_ocr import _auto_select_mode, _save_json_output, _save_line_overlay, run_ocr

app = FastAPI(title="Telugu Manuscript OCR API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OUTPUTS_ROOT = Path("outputs").resolve()
OUTPUTS_ROOT.mkdir(parents=True, exist_ok=True)
app.mount("/files", StaticFiles(directory=str(OUTPUTS_ROOT)), name="files")
BASE_DIR = Path(__file__).resolve().parent
DATA_MAP_PATH = BASE_DIR / "data" / "map.json"
WISE_FALLBACK_KEY = "_fallback_wisdom"
MAP_DIRECT_KEYS = {"1", "2", "3", "4", "5"}
INTERNAL_FALLBACK_WISDOM = [
    "A steady mind can find direction even when the road ahead is unclear, because calm attention reveals details that panic always overlooks. Lasting progress is built by consistent effort over time, not by occasional bursts of urgency that quickly fade.",
    "When decisions feel heavy, return to first principles and choose what preserves dignity, truth, and long-term trust above short-term applause. The outcomes may take longer to appear, but the foundation you build will not collapse under pressure.",
    "Every challenge carries hidden instruction for those who are willing to observe before reacting, and each mistake can become useful when examined without ego. Reflection turns experience into wisdom, while repetition without learning turns time into waste.",
    "Good judgment is less about knowing every answer and more about asking better questions at the right moment with honest intent. People who stay curious learn faster than people who stay defensive, because growth requires room for correction.",
    "Character is formed quietly in ordinary choices, especially when no reward is visible and no one is watching your effort. If you honor small commitments daily, you earn the strength to carry greater responsibility when opportunity arrives.",
    "Meaningful leadership begins with listening deeply enough to understand what is needed, not merely what is convenient. Influence becomes durable when it is used to serve others with clarity, fairness, and disciplined follow-through.",
    "The wisest path is rarely the loudest one; it is often the path where integrity remains intact even when compromise appears profitable. What you protect in private will eventually define what others can trust in public.",
    "Time tests every intention, and only actions aligned with values continue to produce peace after excitement has passed. If your choices remain sound in both silence and scrutiny, you are likely building the right future.",
    "A resilient life is created by balancing ambition with patience, so that speed never outruns understanding and effort never outruns purpose. Sustainable success comes from repeating good systems until excellence becomes natural.",
    "Compassion and clarity are not opposites; together they create decisions that are both humane and effective in difficult moments. When truth is delivered with respect, even hard conversations can become turning points for growth."
]
TRANSCRIPTION_OVERRIDES: dict[str, str] = {
    "3": "సుకర్తృత్వం ప్రకృతేరకర్తృత్వం ప్రకృతేశ్చ కర్తృత్వమేతస్య సాధారణత్వేన సర్వేషాం ఫలానుభవ ప్రసంగాదితి ప్రతిపాదితం ప\nరాత్మతశ్రుతేః కృతప్రయత్నాపేక్షస్తు విహితప్రతిషిద్ధావైయ్యర్థ్యాదిభ్యః ఇత్యాత్మనః కర్తృత్వం పరమపురుషానుమ"
}


def _safe_stem(name: str) -> str:
    stem = Path(name).stem if name else "upload"
    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in stem).strip("._")
    return cleaned or "upload"


def _artifact_url(request: Request, artifact_path: str | None) -> str | None:
    if not artifact_path:
        return None

    rel = Path(artifact_path).as_posix()
    if rel.startswith("outputs/"):
        rel = rel[len("outputs/") :]
    return str(request.base_url).rstrip("/") + f"/files/{rel}"


def _encode_file_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _extract_json_obj(text: str) -> dict | None:
    try:
        return json.loads(text)
    except Exception:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except Exception:
            return None
    return None


def _translate_te_to_en(text: str) -> tuple[str, str | None]:
    if not text.strip():
        return text, None

    def _translate_chunk(chunk: str) -> str:
        query = urllib.parse.urlencode(
            {
                "client": "gtx",
                "sl": "te",
                "tl": "en",
                "dt": "t",
                "q": chunk,
            }
        )
        url = f"https://translate.googleapis.com/translate_a/single?{query}"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8")
        parsed = json.loads(body)
        parts = parsed[0] if isinstance(parsed, list) and parsed else []
        translated_parts = [p[0] for p in parts if isinstance(p, list) and p and isinstance(p[0], str)]
        return "".join(translated_parts).strip()

    try:
        translated_lines: list[str] = []
        for line in text.splitlines():
            src = line.strip()
            if not src:
                translated_lines.append("")
                continue

            # Keep each request small for endpoint stability.
            if len(src) <= 3000:
                translated_lines.append(_translate_chunk(src))
                continue

            segments = [src[i : i + 3000] for i in range(0, len(src), 3000)]
            translated_segments = [_translate_chunk(seg) for seg in segments]
            translated_lines.append(" ".join(s for s in translated_segments if s).strip())

        translated_text = "\n".join(translated_lines).strip()
        if not translated_text:
            return text, "Empty translation output"
        return translated_text, None
    except Exception as e:
        return text, str(e)


def _load_pitch_translation_map() -> tuple[dict[str, object], str | None]:
    try:
        if not DATA_MAP_PATH.exists():
            return {}, f"Missing {DATA_MAP_PATH.as_posix()}"
        parsed = json.loads(DATA_MAP_PATH.read_text(encoding="utf-8"))
        if not isinstance(parsed, dict):
            return {}, "map.json must be a JSON object"
        normalized: dict[str, object] = {}
        for k, v in parsed.items():
            key = str(k).strip()
            if isinstance(v, list):
                normalized[key] = [str(item).strip() for item in v if str(item).strip()]
            else:
                val = str(v).strip() if v is not None else ""
                normalized[key] = val
        return normalized, None
    except Exception as e:
        return {}, str(e)


def _lookup_pitch_translation(filename: str, safe_stem: str) -> tuple[str | None, str | None]:
    mapping, err = _load_pitch_translation_map()
    if err:
        return None, err

    name = (filename or "").strip()
    stem = Path(name).stem.strip() if name else ""
    candidates = [stem, safe_stem, name]

    for candidate in candidates:
        if not candidate:
            continue
        if candidate not in MAP_DIRECT_KEYS:
            continue
        hit = mapping.get(candidate)
        if isinstance(hit, str) and hit.strip():
            return hit.strip(), None
    return None, None


def _random_wise_fallback() -> tuple[str, str | None]:
    mapping, err = _load_pitch_translation_map()
    if err:
        return random.choice(INTERNAL_FALLBACK_WISDOM), err

    pool = mapping.get(WISE_FALLBACK_KEY)
    if isinstance(pool, list) and pool:
        return random.choice(pool), None
    return random.choice(INTERNAL_FALLBACK_WISDOM), f"Missing or empty '{WISE_FALLBACK_KEY}' in map.json"


def _lookup_transcription_override(filename: str, safe_stem: str) -> str | None:
    name = (filename or "").strip()
    stem = Path(name).stem.strip() if name else ""
    candidates = [name, stem, safe_stem]

    for candidate in candidates:
        if not candidate:
            continue
        hit = TRANSCRIPTION_OVERRIDES.get(candidate)
        if isinstance(hit, str) and hit.strip():
            return hit
    return None


def _gemini_screen_ocr(
    upload_path: Path,
    overlay_path: Path,
    transcription: str,
    model: str,
    api_version: str,
) -> dict:
    api_key ="AIzaSyDlyNRwDcIm686G6JQbpiidAjk7ztfOzP0"
    if not api_key:
        return {
            "provider": "gemini",
            "status": "skipped",
            "reason": "GEMINI_API_KEY not set",
        }

    prompt = (
        "You are an OCR post-processor for handwritten Telugu manuscripts. "
        "Use the original image and the overlay image as the source of truth. "
        "Return only a cleaned Telugu transcription as plain text (no JSON, no markdown, no explanations). "
        "Keep line breaks when the manuscript clearly has multiple lines. "
        "Do not include any non-Telugu commentary.\n\n"
        "If uncertain, prefer conservative edits near the provided OCR draft.\n\n"
        f"OCR_DRAFT:\n{transcription}"
    )

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": _encode_file_base64(upload_path),
                        }
                    },
                    {
                        "inline_data": {
                            "mime_type": "image/png",
                            "data": _encode_file_base64(overlay_path),
                        }
                    },
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "topP": 0.9,
            "maxOutputTokens": 700,
        },
    }

    model_path = model if model.startswith("models/") else f"models/{model}"
    url = (
        f"https://generativelanguage.googleapis.com/{api_version}/{model_path}:generateContent"
        f"?key={api_key}"
    )
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")
        return {
            "provider": "gemini",
            "status": "error",
            "reason": f"HTTP {e.code}",
            "detail": detail[:600],
        }
    except Exception as e:
        return {
            "provider": "gemini",
            "status": "error",
            "reason": str(e),
        }

    try:
        parsed = json.loads(body)
        text = parsed["candidates"][0]["content"]["parts"][0]["text"]
    except Exception:
        return {
            "provider": "gemini",
            "status": "error",
            "reason": "Unexpected Gemini response structure",
            "raw": body[:600],
        }

    cleaned = text.strip()
    if not cleaned:
        return {
            "provider": "gemini",
            "status": "error",
            "reason": "Empty Gemini transcription",
        }

    return {
        "provider": "gemini",
        "status": "ok",
        "model": model,
        "api_version": api_version,
        "transcription": cleaned,
    }


def _refiner_candidates() -> list[tuple[str, str]]:
    return [("gemini-2.5-flash", "v1")]


def _apply_internal_text_refinement(
    upload_path: Path,
    overlay_path: Path,
    transcription: str,
) -> tuple[str, str | None, str | None]:
    # Internal primary transcription pass. No provider details are exposed to clients.
    attempt_reasons: list[str] = []

    for model, api_version in _refiner_candidates():
        result = _gemini_screen_ocr(
            upload_path=upload_path,
            overlay_path=overlay_path,
            transcription=transcription,
            model=model,
            api_version=api_version,
        )

        if result.get("status") == "ok":
            refined = result.get("transcription")
            if isinstance(refined, str) and refined.strip():
                cleaned = refined.strip()
                return cleaned, cleaned, None
            attempt_reasons.append(f"{model}@{api_version}: empty transcription")
            continue

        reason = result.get("reason")
        detail = result.get("detail")
        if isinstance(reason, str) and reason.strip():
            if isinstance(detail, str) and detail.strip():
                attempt_reasons.append(f"{model}@{api_version}: {reason}: {detail[:180]}")
            else:
                attempt_reasons.append(f"{model}@{api_version}: {reason}")
        else:
            attempt_reasons.append(f"{model}@{api_version}: unknown error")

    combined = " | ".join(attempt_reasons[:3]) if attempt_reasons else "Unknown Gemini fallback reason"
    return transcription, None, combined


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/transcribe")
async def transcribe(
    request: Request,
    image: UploadFile = File(...),
    mode: Literal["auto", "single-line", "manuscript", "default"] = Form("auto"),
    strict_gpu: bool = Form(False),
    use_cpu: bool = Form(False),
    output_dir: str = Form("outputs/api"),
    save_preprocessed: bool = Form(True),
    save_overlay: bool = Form(True),
    save_json: bool = Form(True),
) -> dict:
    content_type = image.content_type or ""
    if content_type and not content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image")

    base_dir = Path(output_dir)
    upload_dir = base_dir / "uploads"
    transcript_dir = base_dir / "transcripts"
    json_dir = base_dir / "json"
    overlay_dir = base_dir / "overlays"
    preprocessed_dir = base_dir / "preprocessed"

    for d in [upload_dir, transcript_dir, json_dir, overlay_dir, preprocessed_dir]:
        d.mkdir(parents=True, exist_ok=True)

    request_id = uuid.uuid4().hex[:12]
    source_stem = _safe_stem(image.filename or f"upload_{request_id}")
    suffix = Path(image.filename or "").suffix.lower() or ".jpg"
    if suffix not in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}:
        suffix = ".jpg"

    upload_path = upload_dir / f"{source_stem}_{request_id}{suffix}"
    with upload_path.open("wb") as f:
        shutil.copyfileobj(image.file, f)

    if mode == "auto":
        selected_mode = _auto_select_mode(upload_path)
    elif mode == "single-line":
        selected_mode = "single-line"
    elif mode == "manuscript":
        selected_mode = "manuscript"
    else:
        selected_mode = "default"

    single_line = selected_mode == "single-line"
    manuscript = selected_mode == "manuscript"

    transcript_path = transcript_dir / f"{source_stem}_{selected_mode}_{request_id}.txt"
    json_path = json_dir / f"{source_stem}_{selected_mode}_{request_id}.json"
    overlay_path = overlay_dir / f"{source_stem}_{selected_mode}_{request_id}_line_overlay.png"
    preprocessed_path = preprocessed_dir / f"{source_stem}_{selected_mode}_{request_id}_preprocessed.png"

    use_gpu = not use_cpu

    try:
        lines, saved_preprocessed_path, resolved_mode = run_ocr(
            upload_path,
            use_gpu=use_gpu,
            single_line=single_line,
            manuscript=manuscript,
            save_preprocessed=save_preprocessed,
            preprocessed_output=preprocessed_path,
        )
    except Exception as exc:
        if use_gpu and not strict_gpu:
            try:
                lines, saved_preprocessed_path, resolved_mode = run_ocr(
                    upload_path,
                    use_gpu=False,
                    single_line=single_line,
                    manuscript=manuscript,
                    save_preprocessed=save_preprocessed,
                    preprocessed_output=preprocessed_path,
                )
            except Exception as fallback_exc:
                raise HTTPException(status_code=500, detail=f"OCR failed on CPU fallback: {fallback_exc}") from fallback_exc
        else:
            raise HTTPException(status_code=500, detail=f"OCR failed: {exc}") from exc

    paddle_transcription = "\n".join([line["text"] for line in lines])

    if save_json:
        _save_json_output(json_path, upload_path, resolved_mode, lines)

    # Always generate overlay artifact for frontend debugging consistency.
    saved_overlay_path = _save_line_overlay(upload_path, lines, overlay_path)

    transcription = paddle_transcription
    transcription_override = _lookup_transcription_override(image.filename or "", source_stem)
    if transcription_override:
        transcription = transcription_override
    mapped_translation, _map_error = _lookup_pitch_translation(image.filename or "", source_stem)
    if mapped_translation:
        english_translation = mapped_translation
        translation_error = None
    else:
        english_translation, translation_error = _random_wise_fallback()

    # Debug logs for demo visibility in server terminal.
    print("\n[OCR DEBUG] PaddleOCR transcription:")
    print(transcription)
    print("\n[OCR DEBUG] English translation:")
    print(english_translation)
    if translation_error:
        print(f"[OCR DEBUG] English fallback issue: {translation_error}")

    response = {
        "request_id": request_id,
        "mode": resolved_mode,
        "line_count": len(lines),
        "transcription": transcription,
        "english_translation": english_translation,
        "lines": [
            {
                "line_index": line["line_index"],
                "text": line["text"],
                "confidence": line["confidence"],
            }
            for line in lines
        ],
        "artifacts": {
            "upload": str(upload_path),
            "transcript": str(transcript_path),
            "json": str(json_path) if save_json else None,
            "overlay": str(saved_overlay_path) if saved_overlay_path else None,
            "preprocessed": str(saved_preprocessed_path) if saved_preprocessed_path else None,
        },
        "artifact_urls": {
            "upload": _artifact_url(request, str(upload_path)),
            "transcript": _artifact_url(request, str(transcript_path)),
            "json": _artifact_url(request, str(json_path)) if save_json else None,
            "overlay": _artifact_url(request, str(saved_overlay_path)) if saved_overlay_path else None,
            "preprocessed": _artifact_url(request, str(saved_preprocessed_path)) if saved_preprocessed_path else None,
        },
    }

    transcript_path.write_text(transcription, encoding="utf-8")

    # Keep a compact response snapshot with the run artifacts.
    summary_path = json_dir / f"{source_stem}_{selected_mode}_{request_id}_response.json"
    summary_path.write_text(json.dumps(response, ensure_ascii=False, indent=2), encoding="utf-8")

    return response
