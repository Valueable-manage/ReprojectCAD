"""Prepare a rendered sheet picture for a multimodal model.

A scanned PDF page carries no vector geometry, so the offline rule engine cannot
read it. The rendered page is handed to the AI planner as a real multimodal
input, which is what makes 2D->3D work for scanned sheets.
"""
from __future__ import annotations

import base64
import io
from pathlib import Path

from .dxf_reader import DrawingError

MAX_AI_EDGE = 1568          # px - the model's input window (a common vision-model limit)
MAX_AI_PAGE_EDGE = 2200     # px - a rendered drawing sheet keeps more detail than a photo
MAX_AI_BYTES = 4 * 1024 * 1024
DRAWING_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
MAX_DRAWING_PIXELS = 36_000_000


def _pil():
    try:
        from PIL import Image, ImageOps
    except (ImportError, OSError) as exc:
        raise DrawingError("图片组件缺失，请完整解压带图片功能的软件包。") from exc
    return Image, ImageOps


def _open_image(path: Path):
    """Open and normalise a picture (EXIF rotation applied, RGB)."""
    Image, ImageOps = _pil()
    try:
        img = Image.open(path)
        img = ImageOps.exif_transpose(img)   # phones store the orientation in EXIF
        img.load()
    except Exception as exc:
        raise DrawingError(f"图片无法读取：{exc}") from exc
    return img.convert("RGB")


def open_drawing_image(path: Path):
    """Decode an uploaded still image in its displayed EXIF orientation."""
    Image, ImageOps = _pil()
    try:
        with Image.open(path) as original:
            expected = "PNG" if path.suffix.lower() == ".png" else "JPEG"
            if original.format != expected or getattr(original, "n_frames", 1) != 1:
                raise DrawingError("请选择扩展名与内容一致的单帧 PNG 或 JPEG 文件。")
            if original.width * original.height > MAX_DRAWING_PIXELS:
                raise DrawingError("图纸图片超过 3600 万像素，请裁剪后重新上传。")
            with ImageOps.exif_transpose(original) as oriented:
                if "A" in oriented.getbands() or "transparency" in oriented.info:
                    with oriented.convert("RGBA") as rgba:
                        background = Image.new("RGB", oriented.size, "white")
                        background.paste(rgba, mask=rgba.getchannel("A"))
                        return background
                return oriented.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise DrawingError("图纸图片像素过多，请裁剪后重新上传。") from exc
    except (OSError, ValueError) as exc:
        raise DrawingError("图片无法读取，请检查文件是否损坏。") from exc


def read_drawing_image(path: Path, preview: Path) -> dict:
    Image, _ = _pil()
    try:
        with open_drawing_image(path) as image:
            original_size = list(image.size)
            image.thumbnail((3000, 3000), Image.Resampling.LANCZOS)
            image.save(preview, "PNG", compress_level=3)
            preview_size = list(image.size)
    except OSError as exc:
        raise DrawingError("图片预览无法保存，请检查磁盘空间及目录权限。") from exc
    return {"file": path.name, "format": "PNG" if path.suffix.lower() == ".png" else "JPEG",
            "dxf_version": "", "units": "px", "unit_to_mm": None,
            "entities": [], "dims": [], "layers": [], "counts": {}, "bbox": [0, 0, *original_size],
            "title": {"name": path.stem},
            "image": {"size_px": original_size, "preview_size_px": preview_size,
                      "scanned": True, "message": "图片仅提供像素与文字证据，图纸比例未知。"}}


def _fit_window(img, edge: int):
    """Scale so the long edge is exactly *edge* - a small scan is enlarged too,
    which keeps its dimension annotations large enough for the model to read."""
    from PIL import Image
    w, h = img.size
    k = edge / max(w, h)
    if abs(k - 1.0) < 0.01:
        return img
    return img.resize((max(1, round(w * k)), max(1, round(h * k))), Image.LANCZOS)


def ai_payload(preview_path: Path, max_edge: int = MAX_AI_EDGE) -> dict:
    """Base64 payload for a multimodal model: one image, long edge *max_edge* px."""
    img = _open_image(preview_path)
    small = _fit_window(img, max_edge)
    buf = io.BytesIO()
    small.save(buf, "PNG", compress_level=6)
    data = buf.getvalue()
    media = "image/png"
    if len(data) > MAX_AI_BYTES:
        # A noisy scan compresses badly as PNG; fall back to JPEG to stay small.
        buf = io.BytesIO()
        small.save(buf, "JPEG", quality=82)
        data = buf.getvalue()
        media = "image/jpeg"
    return {"media_type": media, "data": base64.b64encode(data).decode("ascii")}
