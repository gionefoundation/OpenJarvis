"""Smart photo curation tool — score, cluster by scene/angle, and curate photos.

Uses OpenCV + Pillow when available, with a graceful fallback to Pillow-only
(and a pure-NumPy/Python fallback for uncompressed BMP/PPM/PGM/PNG if Pillow
is absent). Scores photos on sharpness, brightness/contrast, and optional
face+eye clarity, groups similar shots via 64-bit dHash clustering, keeps the
top ``max_per_scene`` unique angles per scene, moves weaker shots to
``03_Deletable_Review/`` when ``dry_run=False``, and optionally compresses kept
JPEGs to quality=86 while preserving EXIF metadata.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.tools._stubs import BaseTool, ToolSpec

logger = logging.getLogger(__name__)

_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif", ".ppm", ".pgm"})
_JPEG_EXTENSIONS = frozenset({".jpg", ".jpeg"})
_REVIEW_DIR_NAME = "03_Deletable_Review"
_SCENE_HAMMING_THRESHOLD = 12
_DUPLICATE_ANGLE_THRESHOLD = 4

# Optional runtime backends (lazy-checked so module import never fails)
try:
    import cv2  # type: ignore[import-not-found]
except ImportError:
    cv2 = None  # type: ignore[assignment]

try:
    from PIL import Image, ImageOps  # type: ignore[import-not-found]
except ImportError:
    Image = None  # type: ignore[assignment]
    ImageOps = None  # type: ignore[assignment]

_FACE_CASCADE: Any = None
_EYE_CASCADE: Any = None
_CASCADES_LOADED = False


def _get_cascades() -> Tuple[Any, Any]:
    """Load OpenCV Haar cascades once if cv2 is available."""
    global _FACE_CASCADE, _EYE_CASCADE, _CASCADES_LOADED
    if _CASCADES_LOADED:
        return _FACE_CASCADE, _EYE_CASCADE
    _CASCADES_LOADED = True
    if cv2 is None:
        return None, None
    try:
        haar_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
        if haar_dir:
            face_path = Path(haar_dir) / "haarcascade_frontalface_default.xml"
            eye_path = Path(haar_dir) / "haarcascade_eye.xml"
            if face_path.exists():
                fc = cv2.CascadeClassifier(str(face_path))
                if not fc.empty():
                    _FACE_CASCADE = fc
            if eye_path.exists():
                ec = cv2.CascadeClassifier(str(eye_path))
                if not ec.empty():
                    _EYE_CASCADE = ec
    except Exception as exc:
        logger.debug("Haar cascade initialization skipped: %s", exc)
    return _FACE_CASCADE, _EYE_CASCADE


def _decode_png_gray(data: bytes) -> Optional[np.ndarray]:
    """Minimal pure-Python/NumPy 8-bit PNG decoder for Pillow-less fallback."""
    if len(data) < 24 or data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    pos = 8
    width = height = bit_depth = color_type = 0
    idat_chunks: List[bytes] = []
    while pos + 8 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk_data = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR" and len(chunk_data) >= 13:
            width, height, bit_depth, color_type = struct.unpack(">IIBB", chunk_data[:10])
        elif ctype == b"IDAT":
            idat_chunks.append(chunk_data)
        elif ctype == b"IEND":
            break
    if not width or not height or bit_depth != 8 or not idat_chunks:
        return None
    channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(color_type)
    if channels is None:
        return None
    try:
        raw = zlib.decompress(b"".join(idat_chunks))
    except zlib.error:
        return None
    stride = width * channels
    expected = height * (1 + stride)
    if len(raw) < expected:
        return None
    out = np.zeros((height, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.uint8)
    for y in range(height):
        row_start = y * (1 + stride)
        filt = raw[row_start]
        row = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=row_start + 1).copy()
        if filt == 1:
            for x in range(channels, stride):
                row[x] = (int(row[x]) + int(row[x - channels])) & 0xFF
        elif filt == 2:
            row = ((row.astype(np.uint16) + prev.astype(np.uint16)) & 0xFF).astype(np.uint8)
        elif filt == 3:
            for x in range(stride):
                left = int(row[x - channels]) if x >= channels else 0
                row[x] = (int(row[x]) + ((left + int(prev[x])) >> 1)) & 0xFF
        elif filt == 4:
            for x in range(stride):
                a = int(row[x - channels]) if x >= channels else 0
                b = int(prev[x])
                c = int(prev[x - channels]) if x >= channels else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[x] = (int(row[x]) + pr) & 0xFF
        out[y] = row
        prev = row
    img = out.reshape((height, width, channels))
    if channels == 1:
        return img[:, :, 0]
    if channels == 2:
        return img[:, :, 0]
    rgb = img[:, :, :3].astype(np.float32)
    return (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.uint8)


def _load_grayscale(path: Path) -> Tuple[Optional[np.ndarray], str]:
    """Load an image as a 2D uint8 grayscale array using the best available backend."""
    if cv2 is not None:
        try:
            arr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if arr is not None and arr.size > 0:
                return arr, "opencv"
        except Exception as exc:
            logger.debug("cv2 load failed for %s: %s", path.name, exc)

    if Image is not None:
        try:
            with Image.open(path) as img:
                if ImageOps is not None:
                    img = ImageOps.exif_transpose(img)
                gray = img.convert("L")
                return np.asarray(gray, dtype=np.uint8), "pillow"
        except Exception as exc:
            logger.debug("Pillow load failed for %s: %s", path.name, exc)

    # Pure-Python/NumPy fallback for PNG/BMP/PGM/PPM
    suffix = path.suffix.lower()
    try:
        data = path.read_bytes()
        if suffix == ".png":
            arr = _decode_png_gray(data)
            if arr is not None:
                return arr, "numpy_fallback"
        if suffix == ".bmp" and len(data) >= 54 and data[:2] == b"BM":
            offset = struct.unpack("<I", data[10:14])[0]
            w, h = struct.unpack("<ii", data[18:26])
            bpp = struct.unpack("<H", data[28:30])[0]
            if w > 0 and h != 0 and bpp in {8, 24, 32}:
                abs_h = abs(h)
                ch = bpp // 8
                row_stride = ((w * ch + 3) // 4) * 4
                if len(data) >= offset + row_stride * abs_h:
                    buf = np.frombuffer(data, dtype=np.uint8, count=row_stride * abs_h, offset=offset)
                    rows = buf.reshape((abs_h, row_stride))[:, : w * ch]
                    if h > 0:
                        rows = rows[::-1]
                    if ch == 1:
                        return rows.copy(), "numpy_fallback"
                    bgr = rows.reshape((abs_h, w, ch))[:, :, :3].astype(np.float32)
                    gray = (0.114 * bgr[:, :, 0] + 0.587 * bgr[:, :, 1] + 0.299 * bgr[:, :, 2]).astype(np.uint8)
                    return gray, "numpy_fallback"
    except Exception as exc:
        logger.debug("Fallback load failed for %s: %s", path.name, exc)

    return None, "unavailable"


def _compute_dhash(gray: np.ndarray) -> int:
    """Compute a 64-bit difference hash (dHash) from a 2D grayscale array."""
    h, w = gray.shape[:2]
    if cv2 is not None:
        resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    elif Image is not None:
        pil_img = Image.fromarray(gray, mode="L").resize((9, 8), Image.Resampling.BILINEAR)
        resized = np.asarray(pil_img, dtype=np.uint8)
    else:
        ys = np.linspace(0, max(0, h - 1), 8).astype(int)
        xs = np.linspace(0, max(0, w - 1), 9).astype(int)
        resized = gray[np.ix_(ys, xs)]

    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def _hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _laplacian_variance(gray: np.ndarray) -> float:
    """Compute sharpness via 2D Laplacian variance."""
    if cv2 is not None:
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    g = gray.astype(np.float64)
    lap = (
        g[:-2, 1:-1]
        + g[2:, 1:-1]
        + g[1:-1, :-2]
        + g[1:-1, 2:]
        - 4.0 * g[1:-1, 1:-1]
    )
    return float(lap.var())


def _face_eye_clarity(gray: np.ndarray) -> Tuple[int, int, float]:
    """Return (faces_detected, eyes_detected, clarity_bonus)."""
    face_cascade, eye_cascade = _get_cascades()
    if face_cascade is None or cv2 is None:
        return 0, 0, 0.0
    try:
        # Downscale large images for fast detection
        h, w = gray.shape[:2]
        scale = 1.0
        max_dim = max(h, w)
        if max_dim > 1000:
            scale = 1000.0 / max_dim
            small = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))))
        else:
            small = gray
        faces = face_cascade.detectMultiScale(small, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
        n_faces = len(faces)
        if n_faces == 0:
            return 0, 0, 0.0
        n_eyes = 0
        eye_sharpness = 0.0
        for (x, y, fw, fh) in faces:
            roi = small[y : y + fh, x : x + fw]
            if eye_cascade is not None and roi.size > 0:
                eyes = eye_cascade.detectMultiScale(roi, scaleFactor=1.1, minNeighbors=3, minSize=(8, 8))
                n_eyes += len(eyes)
            eye_sharpness += float(cv2.Laplacian(roi, cv2.CV_64F).var()) if roi.size > 0 else 0.0
        avg_face_sharp = eye_sharpness / max(1, n_faces)
        bonus = min(25.0, n_faces * 6.0 + n_eyes * 4.0 + min(10.0, avg_face_sharp / 50.0))
        return n_faces, n_eyes, round(bonus, 2)
    except Exception as exc:
        logger.debug("Face/eye detection skipped: %s", exc)
        return 0, 0, 0.0


@dataclass
class _PhotoAnalysis:
    path: Path
    filename: str
    score: float
    sharpness: float
    brightness: float
    contrast: float
    faces: int
    eyes: int
    face_bonus: float
    dhash: int
    backend: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "filename": self.filename,
            "path": str(self.path),
            "score": round(self.score, 2),
            "sharpness": round(self.sharpness, 2),
            "brightness": round(self.brightness, 2),
            "contrast": round(self.contrast, 2),
            "faces": self.faces,
            "eyes": self.eyes,
            "dhash": f"{self.dhash:016x}",
            "backend": self.backend,
        }


def _score_photo(path: Path) -> _PhotoAnalysis:
    """Compute composite quality score (0..100+) and dHash for one photo."""
    gray, backend = _load_grayscale(path)
    if gray is None:
        # Unreadable without Pillow/cv2 (e.g., JPEG when Pillow is not installed):
        # fall back to deterministic file-size/byte hash so clustering/listing stays safe.
        raw = path.read_bytes()
        h = zlib.crc32(raw) & 0xFFFFFFFFFFFFFFFF
        return _PhotoAnalysis(
            path=path,
            filename=path.name,
            score=10.0,
            sharpness=0.0,
            brightness=128.0,
            contrast=0.0,
            faces=0,
            eyes=0,
            face_bonus=0.0,
            dhash=h,
            backend=backend,
        )

    sharpness = _laplacian_variance(gray)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    faces, eyes, face_bonus = _face_eye_clarity(gray)
    dhash = _compute_dhash(gray)

    # Normalize components into a 0..100+ composite score
    sharp_score = min(50.0, math.log1p(max(0.0, sharpness)) * 4.0)
    # Ideal mid-tone brightness around 128; penalize very dark (<35) or blown-out (>225)
    bright_penalty = abs(brightness - 128.0) / 128.0
    bright_score = max(0.0, 20.0 * (1.0 - bright_penalty))
    contrast_score = min(20.0, (contrast / 64.0) * 20.0)

    total = sharp_score + bright_score + contrast_score + face_bonus
    return _PhotoAnalysis(
        path=path,
        filename=path.name,
        score=total,
        sharpness=sharpness,
        brightness=brightness,
        contrast=contrast,
        faces=faces,
        eyes=eyes,
        face_bonus=face_bonus,
        dhash=dhash,
        backend=backend,
    )


def _cluster_scenes(
    photos: List[_PhotoAnalysis],
    *,
    scene_threshold: int = _SCENE_HAMMING_THRESHOLD,
) -> List[List[_PhotoAnalysis]]:
    """Group photos into scene clusters using dHash Hamming distance."""
    clusters: List[List[_PhotoAnalysis]] = []
    reps: List[int] = []
    for photo in photos:
        best_idx = -1
        best_dist = scene_threshold + 1
        for idx, rep_hash in enumerate(reps):
            dist = _hamming_distance(photo.dhash, rep_hash)
            if dist <= scene_threshold and dist < best_dist:
                best_dist = dist
                best_idx = idx
        if best_idx >= 0:
            clusters[best_idx].append(photo)
        else:
            clusters.append([photo])
            reps.append(photo.dhash)
    return clusters


def _compress_jpeg_preserve_exif(path: Path, quality: int = 86) -> bool:
    """Re-encode a JPEG to ``quality`` while preserving EXIF metadata."""
    if Image is None or path.suffix.lower() not in _JPEG_EXTENSIONS:
        return False
    try:
        with Image.open(path) as img:
            exif_bytes = img.info.get("exif")
            rgb = img.convert("RGB") if img.mode not in {"RGB", "L"} else img
            save_kwargs: Dict[str, Any] = {"format": "JPEG", "quality": quality, "optimize": True}
            if exif_bytes:
                save_kwargs["exif"] = exif_bytes
            rgb.save(path, **save_kwargs)
        return True
    except Exception as exc:
        logger.debug("JPEG compression failed for %s: %s", path.name, exc)
        return False


def _unique_dest(dest_dir: Path, filename: str) -> Path:
    candidate = dest_dir / filename
    if not candidate.exists():
        return candidate
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    idx = 1
    while candidate.exists():
        candidate = dest_dir / f"{stem}_{idx}{suffix}"
        idx += 1
    return candidate


def photo_curate(
    folder_path: str,
    dry_run: bool = True,
    compress: bool = False,
    max_per_scene: int = 2,
) -> Dict[str, Any]:
    """Score, cluster, and curate photos in ``folder_path``.

    Args:
        folder_path: Directory containing photos to curate.
        dry_run: When True (default), report planned actions without moving or modifying files.
        compress: When True and ``dry_run=False``, compress kept JPEGs to quality=86 preserving EXIF.
        max_per_scene: Maximum unique-angle photos to keep per scene cluster.
    """
    if not folder_path:
        return {"success": False, "error": "folder_path is required."}

    root = Path(folder_path).expanduser()
    if not root.exists() or not root.is_dir():
        return {"success": False, "error": f"Folder not found or not a directory: {folder_path}"}

    max_keep = max(1, int(max_per_scene))
    image_files = sorted(
        p
        for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
    )

    if not image_files:
        return {
            "success": True,
            "dry_run": bool(dry_run),
            "folder_path": str(root),
            "total_photos": 0,
            "scenes_count": 0,
            "kept": [],
            "review_deletable": [],
            "compressed": [],
            "scenes": [],
        }

    analyses = [_score_photo(p) for p in image_files]
    clusters = _cluster_scenes(analyses)

    kept: List[_PhotoAnalysis] = []
    review_deletable: List[_PhotoAnalysis] = []
    scenes_summary: List[Dict[str, Any]] = []

    for scene_idx, cluster in enumerate(clusters, start=1):
        ranked = sorted(cluster, key=lambda item: (-item.score, item.filename.lower()))
        scene_kept: List[_PhotoAnalysis] = []
        scene_review: List[_PhotoAnalysis] = []
        for candidate in ranked:
            is_near_dup = any(
                _hamming_distance(candidate.dhash, k.dhash) <= _DUPLICATE_ANGLE_THRESHOLD
                for k in scene_kept
            )
            if len(scene_kept) < max_keep and not is_near_dup:
                scene_kept.append(candidate)
            else:
                scene_review.append(candidate)

        kept.extend(scene_kept)
        review_deletable.extend(scene_review)
        scenes_summary.append(
            {
                "scene_id": scene_idx,
                "total": len(cluster),
                "kept": [p.to_dict() for p in scene_kept],
                "review_deletable": [p.to_dict() for p in scene_review],
            }
        )

    moved_files: List[Dict[str, str]] = []
    compressed_files: List[str] = []

    if not dry_run:
        if review_deletable:
            review_dir = root / _REVIEW_DIR_NAME
            review_dir.mkdir(parents=True, exist_ok=True)
            for item in review_deletable:
                dest = _unique_dest(review_dir, item.filename)
                shutil.move(str(item.path), str(dest))
                moved_files.append({"from": str(item.path), "to": str(dest)})

        if compress:
            for item in kept:
                if _compress_jpeg_preserve_exif(item.path, quality=86):
                    compressed_files.append(item.filename)

    backends_used = sorted({a.backend for a in analyses})
    return {
        "success": True,
        "dry_run": bool(dry_run),
        "backend": backends_used[0] if len(backends_used) == 1 else ", ".join(backends_used),
        "folder_path": str(root),
        "max_per_scene": max_keep,
        "total_photos": len(analyses),
        "scenes_count": len(clusters),
        "kept_count": len(kept),
        "review_count": len(review_deletable),
        "kept": [p.filename for p in kept],
        "review_deletable": [p.filename for p in review_deletable],
        "moved": moved_files,
        "compressed": compressed_files,
        "scenes": scenes_summary,
    }


@ToolRegistry.register("photo_curate")
class PhotoCurateTool(BaseTool):
    """Score, cluster by scene/angle, and curate photos in a folder."""

    tool_id = "photo_curate"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="photo_curate",
            description=(
                "Analyze photos in a folder for sharpness, brightness/contrast, "
                "face+eye clarity, and dHash scene/angle clustering. Keeps top "
                "max_per_scene unique angles per scene and moves weaker shots to "
                "03_Deletable_Review/ when dry_run=False."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "folder_path": {
                        "type": "string",
                        "description": "Path to the folder containing photos to curate.",
                    },
                    "dry_run": {
                        "type": "boolean",
                        "description": "Preview curation results without moving/modifying files (default True).",
                        "default": True,
                    },
                    "compress": {
                        "type": "boolean",
                        "description": "Compress kept JPEGs to quality=86 preserving EXIF when dry_run=False.",
                        "default": False,
                    },
                    "max_per_scene": {
                        "type": "integer",
                        "description": "Maximum unique-angle photos to keep per scene cluster (default 2).",
                        "default": 2,
                    },
                },
                "required": ["folder_path"],
            },
            category="media",
        )

    def execute(self, **params: Any) -> ToolResult:
        folder_path = str(params.get("folder_path", "")).strip()
        dry_run = bool(params.get("dry_run", True))
        compress = bool(params.get("compress", False))
        try:
            max_per_scene = int(params.get("max_per_scene", 2))
        except (TypeError, ValueError):
            max_per_scene = 2

        result = photo_curate(
            folder_path=folder_path,
            dry_run=dry_run,
            compress=compress,
            max_per_scene=max_per_scene,
        )
        return ToolResult(
            tool_name="photo_curate",
            content=json.dumps(result, indent=2),
            success=bool(result.get("success", False)),
        )


__all__ = ["PhotoCurateTool", "photo_curate"]
