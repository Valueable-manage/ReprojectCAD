"""Read the printed annotations of a sheet with a vision model.

The geometry of a sheet is exact and comes from the parser. What the parser cannot
give is the number printed next to a dimension line when the sheet has no text
layer: the local OCR reads most of them and misreads the rest (a diameter sign
becomes a zero, a digit is lost, a small callout is skipped). This module asks a
vision model to read the same rendered page and returns its readings in the shape
of core/ocr.py. core/prep.py takes them as a second, separate layer: they add the
printed values the local OCR missed, and each one still has to match a distance
measured on the sheet. They never take part in cutting the sheet into regions and
views - a box read off a picture is only approximate, and a view must never be
sliced by one.

Nothing here is a measurement: a reading is a number and a rough position. The
two points a dimension spans always come from the geometry.
"""
from __future__ import annotations

import base64
import io
from pathlib import Path

from . import ai_planner
from . import ocr

MAX_EDGE = 2000            # px - long edge of the picture handed to the model
MAX_BYTES = 4 * 1024 * 1024

SYSTEM = """You read the printed annotations of an engineering drawing sheet.

Report every number and symbol printed on the sheet as a dimension, a radius, a diameter
or a scale, exactly as it is written. Do not compute anything, do not convert a value, do
not guess a number that is not printed, and never report the size of a shape you see.

What to read:
  - linear dimensions: 100, 30.5, 2x40
  - diameters and radii: Ø50, Φ50, R20, 2-Ø8.5
  - the drawing scale: 1:2
  - short notes that belong to the part (material, quantity, a technical requirement)

What to ignore: the sheet border, the title block, the company logo, the page footer, a web
address, a copyright line and the letters A/B/C of a drawing frame.

box_px is where the text sits in the picture you were given, in pixels with the origin at
the top-left corner. Give the box of the text itself, not of the dimension line.

Return ONLY a JSON object:
{"readings": [{"text": "100", "kind": "linear|diameter|radius|scale|note",
               "box_px": [x0, y0, x1, y1], "confidence": 0.0-1.0}],
 "notes": ["..."]}
"""

USER_HINT = ("Read every printed dimension of this sheet and return the JSON object. "
             "The picture is the whole sheet at its printed size.")


def available(settings: dict) -> bool:
    """True when a vision model is configured for this machine."""
    ai = settings.get("ai") or {}
    return bool(ai.get("openai_api_key") and ai.get("openai_base_url")
                and ai.get("openai_model") and ai_planner.vision_ok(ai))


def _payload(preview: Path) -> tuple[dict, tuple[int, int]]:
    """The sheet as a multimodal payload plus the pixel size that was sent."""
    from PIL import Image
    img = Image.open(preview).convert("RGB")
    w, h = img.size
    k = MAX_EDGE / max(w, h)
    if abs(k - 1.0) > 0.01:
        img = img.resize((max(1, round(w * k)), max(1, round(h * k))), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, "PNG", compress_level=6)
    data, media = buf.getvalue(), "image/png"
    if len(data) > MAX_BYTES:
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=82)
        data, media = buf.getvalue(), "image/jpeg"
    return {"media_type": media, "data": base64.b64encode(data).decode("ascii")}, img.size


def read_sheet(preview: Path, page_mm, settings: dict) -> dict:
    """Read the printed annotations of a rendered sheet.

    Returns the shape of core.ocr.read_sheet - {"dimension_values", "notes", "texts"} -
    plus "engine", "usage" and "cost_usd" for the job record. An empty dict means there
    was nothing to read or no vision model to read it with.
    """
    if not preview.is_file() or not available(settings):
        return {}
    ai = settings["ai"]
    openai = ai_planner._sdk("openai")
    payload, (pw, ph) = _payload(preview)
    client = openai.OpenAI(api_key=ai["openai_api_key"], base_url=ai["openai_base_url"],
                           timeout=300, max_retries=1)
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": [
            {"type": "text", "text": USER_HINT},
            {"type": "image_url",
             "image_url": {"url": f"data:{payload['media_type']};base64,{payload['data']}"}},
        ]},
    ]
    kwargs: dict = {"response_format": {"type": "json_object"}, "temperature": 0.0}
    model = ai.get("openai_model") or ""
    kwargs.update(ai_planner.thinking_options(ai, limit=16384))
    # providers reject parameters their models do not know: drop the offending one and
    # try again instead of losing the whole reading
    drop_order = ("temperature", "response_format", "extra_body", "max_tokens")
    resp = None
    last_exc: Exception | None = None
    for _ in range(len(drop_order) + 1):
        try:
            resp = client.chat.completions.create(model=model, messages=messages, **kwargs)
            break
        except Exception as exc:
            last_exc = exc
            rejected = isinstance(exc, getattr(openai, "BadRequestError", ())) \
                or getattr(exc, "status_code", None) in (400, 422)
            if not rejected:
                break
            message = str(getattr(exc, "message", "") or exc)
            drop = next((n for n in drop_order if n in kwargs and n in message), None)
            if drop is None:
                drop = next((n for n in drop_order if n in kwargs), None)
            if drop is None:
                break
            kwargs.pop(drop)
    if resp is None:
        raise ai_planner.AIError(f"视觉读标注失败：{ai_planner._api_message(last_exc)}") from last_exc
    try:
        text = resp.choices[0].message.content or ""
    except (AttributeError, IndexError):
        return {}
    try:
        data = ai_planner._extract_json(text)
    except ai_planner.AIError:
        return {}
    usage = ai_planner._usage_dict(getattr(resp, "usage", None))
    kx = pw / float(page_mm[0]) if page_mm and page_mm[0] else 1.0
    ky = ph / float(page_mm[1]) if page_mm and page_mm[1] else 1.0
    entries: list[dict] = []
    dims: set[str] = set()
    for r in data.get("readings") or []:
        if not isinstance(r, dict):
            continue
        text = str(r.get("text") or "").strip()
        if not text:
            continue
        try:
            x0, y0, x1, y1 = [float(v) for v in (r.get("box_px") or [0, 0, 0, 0])[:4]]
        except (TypeError, ValueError):
            continue
        rect = [max(0.0, min(x0, x1)), max(0.0, min(y0, y1)),
                min(float(pw), max(x0, x1)), min(float(ph), max(y0, y1))]
        try:
            score = float(r.get("confidence") or 0.0)
        except (TypeError, ValueError):
            score = 0.0
        entries.append({"text": text, "score": round(min(1.0, max(0.0, score)), 2),
                        "box_px": [round(v) for v in rect],
                        "box_mm": [round(rect[0] / kx, 1), round(rect[1] / ky, 1),
                                   round(rect[2] / kx, 1), round(rect[3] / ky, 1)],
                        "source": "vision"})
        if ocr.is_callout(text):
            for match in ocr._TOKEN.finditer(text):
                value = match.group(0).strip().replace(" ", "")
                if ocr._HAS_DIGIT.search(value):
                    dims.add(value)
    notes = [str(n).strip() for n in (data.get("notes") or []) if str(n).strip()]
    entries.sort(key=lambda e: (e["box_px"][1], e["box_px"][0]))
    return {"dimension_values": sorted(dims, key=lambda s: (len(s), s)),
            "notes": notes[:60],
            "texts": entries[:160],
            "engine": f"openai:{model}",
            "usage": usage,
            "cost_usd": ai_planner.estimate_cost(model, usage)}


