"""Operador de generación automática de cabello 3D en CPU (MediaPipe / OpenCV + Curvas Bézier)."""

import contextlib
import math
import os
import random
import threading
import time

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from .... import ClassManager
from ....services import LogService
from ....services import ObjectService
from ...mpfboperator import MpfbOperator
from ..ai_headshot_properties import (
    AI_HEADSHOT_PROPERTIES,
    HAIR_SEGMENTER_PATH,
    get_hair_model_status,
)

_LOG = LogService.get_logger("ai_headshot.operators.generate_hair")

HAIR_SEGMENTER_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "hair_segmenter/float32/latest/hair_segmenter.tflite"
)
_MIN_MODEL_BYTES = 100 * 1024
_DOWNLOAD_TIMER_INTERVAL = 0.5

SCALP_OBJ_NAME = "AI_Hair_Scalp"
STRANDS_OBJ_NAME = "AI_Hair_Strands"
TAPER_OBJ_NAME = "AI_Hair_Taper"
HAIR_MAT_NAME = "AI_Hair_Material"

_HEAD_BONE_CANDIDATES = (
    "head",
    "DEF-spine.006",
    "Head",
    "ORG-spine.006",
    "spine.006",
    "mixamorig:Head",
)

_GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))

_HAIR_DL_LOCK = threading.Lock()
_HAIR_DL_STATE = {
    "running": False,
    "completed": False,
    "dirty": False,
    "status_text": "",
    "error_message": "",
    "scene_name": "",
}


def _srgb_to_linear(channel):
    """Convierte un componente de color sRGB [0, 1] a lineal para Principled BSDF."""
    c = max(0.0, min(1.0, float(channel)))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _tag_view3d_redraw():
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for window in getattr(wm, "windows", ()):
        screen = getattr(window, "screen", None)
        if screen is None:
            continue
        for area in getattr(screen, "areas", ()):
            if getattr(area, "type", None) == 'VIEW_3D':
                area.tag_redraw()


def is_downloading_hair_model():
    """Indica de forma segura entre hilos si hair_segmenter.tflite se está descargando."""
    with _HAIR_DL_LOCK:
        return bool(_HAIR_DL_STATE["running"])


def download_hair_segmenter_sync(dest_path=HAIR_SEGMENTER_PATH, url=HAIR_SEGMENTER_URL, timeout=30):
    """Descarga hair_segmenter.tflite de forma atómica con validación de tamaño y contenido."""
    import urllib.request  # Lazy import

    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    part_path = f"{dest_path}.part"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; MPFB2-AI-Hair/1.0)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            with open(part_path, "wb") as out_fh:
                while True:
                    chunk = resp.read(64 * 1024)
                    if not chunk:
                        break
                    out_fh.write(chunk)

        size_bytes = os.path.getsize(part_path) if os.path.isfile(part_path) else 0
        if size_bytes < _MIN_MODEL_BYTES:
            raise RuntimeError(
                f"hair_segmenter.tflite descargado demasiado pequeño ({size_bytes} bytes)."
            )
        with open(part_path, "rb") as check_fh:
            head = check_fh.read(256).lstrip().lower()
        if head.startswith(b"<!doctype html") or head.startswith(b"<html"):
            raise RuntimeError("El servidor devolvió HTML en lugar de hair_segmenter.tflite.")

        os.replace(part_path, dest_path)
        return dest_path
    except Exception:
        if os.path.exists(part_path):
            with contextlib.suppress(OSError):
                os.unlink(part_path)
        raise


def _hair_download_worker(dest_path, url):
    try:
        download_hair_segmenter_sync(dest_path=dest_path, url=url)
        with _HAIR_DL_LOCK:
            _HAIR_DL_STATE.update({
                "running": False,
                "completed": True,
                "dirty": True,
                "status_text": "Modelo segmentador de cabello descargado",
                "error_message": "",
            })
    except Exception as exc:
        _LOG.warn("Background hair_segmenter.tflite download failed", exc)
        with _HAIR_DL_LOCK:
            _HAIR_DL_STATE.update({
                "running": False,
                "completed": True,
                "dirty": True,
                "status_text": "",
                "error_message": f"No se pudo descargar hair_segmenter.tflite: {exc}",
            })


def _poll_hair_download_timer():
    with _HAIR_DL_LOCK:
        dirty = bool(_HAIR_DL_STATE["dirty"])
        running = bool(_HAIR_DL_STATE["running"])
        completed = bool(_HAIR_DL_STATE["completed"])
        status_text = _HAIR_DL_STATE["status_text"]
        scene_name = _HAIR_DL_STATE["scene_name"]
        _HAIR_DL_STATE["dirty"] = False

    scenes = getattr(bpy.data, "scenes", None)
    scene = scenes.get(scene_name) if scenes is not None and scene_name else None
    if scene is None:
        scene = getattr(bpy.context, "scene", None)

    if dirty and scene is not None:
        if status_text:
            AI_HEADSHOT_PROPERTIES.set_value("status", status_text, entity_reference=scene)
        _tag_view3d_redraw()

    if completed and not running:
        return None
    return _DOWNLOAD_TIMER_INTERVAL


def start_hair_model_download_async(scene=None, dest_path=HAIR_SEGMENTER_PATH, url=HAIR_SEGMENTER_URL):
    """Inicia la descarga en segundo plano de hair_segmenter.tflite si aún no existe."""
    if os.path.isfile(dest_path):
        return False
    if not getattr(bpy.app, "online_access", True):
        _LOG.debug("Offline mode enabled; skipping hair_segmenter.tflite download")
        return False

    with _HAIR_DL_LOCK:
        if _HAIR_DL_STATE["running"]:
            return True
        _HAIR_DL_STATE.update({
            "running": True,
            "completed": False,
            "dirty": True,
            "status_text": "Descargando hair_segmenter.tflite en segundo plano...",
            "error_message": "",
            "scene_name": getattr(scene, "name", "") if scene is not None else "",
        })

    worker = threading.Thread(
        target=_hair_download_worker,
        args=(dest_path, url),
        daemon=True,
    )
    worker.start()

    timers = getattr(bpy.app, "timers", None)
    if timers is not None:
        try:
            if not timers.is_registered(_poll_hair_download_timer):
                timers.register(_poll_hair_download_timer, first_interval=0.4)
        except Exception as exc:
            _LOG.debug("Could not register hair download timer", exc)
    return True


def cancel_active_hair_download(scene=None):
    """Limpia el estado y desregistra el timer de descarga al desactivar el add-on."""
    with _HAIR_DL_LOCK:
        _HAIR_DL_STATE.update({
            "running": False,
            "completed": True,
            "dirty": False,
            "status_text": "",
            "error_message": "",
        })

    timers = getattr(bpy.app, "timers", None)
    if timers is not None:
        try:
            if timers.is_registered(_poll_hair_download_timer):
                timers.unregister(_poll_hair_download_timer)
        except Exception as exc:
            _LOG.debug("Could not unregister hair download timer", exc)

    if scene is not None:
        _tag_view3d_redraw()


def _resolve_face_reference(img_bgr, landmarks_px=None):
    """Obtiene referencias faciales 2D (frente, cejas, orejas, mentón) usando MediaPipe o OpenCV."""
    import cv2  # Lazy import
    import numpy as np  # Lazy import

    h, w = img_bgr.shape[:2]

    if landmarks_px is not None and len(landmarks_px) >= 455:
        lm = np.asarray(landmarks_px, dtype=np.float32)
        forehead_y = float(lm[10, 1])
        chin_y = float(lm[152, 1])
        left_ear_x = float(min(lm[234, 0], lm[454, 0]))
        right_ear_x = float(max(lm[234, 0], lm[454, 0]))
        ear_y = float(0.5 * (lm[234, 1] + lm[454, 1]))
        brow_y = float(0.5 * (lm[70, 1] + lm[300, 1]))
        center_x = float(0.5 * (left_ear_x + right_ear_x))
        face_width = max(right_ear_x - left_ear_x, w * 0.15)
        face_height = max(chin_y - forehead_y, h * 0.2)
        return {
            "center_x": center_x,
            "forehead_y": forehead_y,
            "brow_y": max(brow_y, forehead_y + 0.08 * face_height),
            "ear_y": ear_y,
            "chin_y": chin_y,
            "left_ear_x": left_ear_x,
            "right_ear_x": right_ear_x,
            "face_width": face_width,
            "face_height": face_height,
        }

    # MediaPipe 0.10.x (habitual en Blender) todavía expone mp.solutions.face_mesh
    try:
        import mediapipe as mp  # Lazy import

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            with mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=0.5,
            ) as face_mesh:
                results = face_mesh.process(img_rgb)
            if results and results.multi_face_landmarks:
                raw_lm = results.multi_face_landmarks[0].landmark
                pts = np.array([[p.x * w, p.y * h] for p in raw_lm], dtype=np.float32)
                return _resolve_face_reference(img_bgr, landmarks_px=pts)
    except Exception as exc:
        _LOG.debug("MediaPipe FaceMesh unavailable for hair reference", exc)

    # Respaldo compatible con MediaPipe 1.5+ / entornos sin mp.solutions: OpenCV Haar Cascade
    try:
        haarcascades = getattr(getattr(cv2, "data", None), "haarcascades", "")
        cascade_path = os.path.join(haarcascades, "haarcascade_frontalface_default.xml") if haarcascades else ""
        if cascade_path and os.path.isfile(cascade_path):
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            detector = cv2.CascadeClassifier(cascade_path)
            faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
            if len(faces) > 0:
                fx, fy, fw, fh = max(faces, key=lambda r: int(r[2]) * int(r[3]))
                return {
                    "center_x": float(fx + fw * 0.5),
                    "forehead_y": float(fy + fh * 0.08),
                    "brow_y": float(fy + fh * 0.30),
                    "ear_y": float(fy + fh * 0.48),
                    "chin_y": float(fy + fh * 0.98),
                    "left_ear_x": float(fx),
                    "right_ear_x": float(fx + fw),
                    "face_width": float(max(fw, w * 0.15)),
                    "face_height": float(max(fh * 0.9, h * 0.2)),
                }
    except Exception as exc:
        _LOG.debug("OpenCV Haar cascade unavailable for hair reference", exc)

    # Heurística estándar de retrato frontal centrado
    face_w = w * 0.42
    face_h = h * 0.46
    cx = w * 0.5
    forehead_y = h * 0.25
    return {
        "center_x": float(cx),
        "forehead_y": float(forehead_y),
        "brow_y": float(forehead_y + face_h * 0.24),
        "ear_y": float(forehead_y + face_h * 0.46),
        "chin_y": float(forehead_y + face_h),
        "left_ear_x": float(cx - face_w * 0.5),
        "right_ear_x": float(cx + face_w * 0.5),
        "face_width": float(face_w),
        "face_height": float(face_h),
    }


def _segment_hair_mediapipe(img_bgr, model_path):
    """Segmenta el cabello usando MediaPipe Tasks ImageSegmenter y hair_segmenter.tflite."""
    import cv2  # Lazy import
    import mediapipe as mp  # Lazy import
    from mediapipe.tasks import python as mp_python  # Lazy import
    from mediapipe.tasks.python import vision as mp_vision  # Lazy import
    import numpy as np  # Lazy import

    img_rgb = np.ascontiguousarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)

    options = mp_vision.ImageSegmenterOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp_vision.RunningMode.IMAGE,
        output_category_mask=True,
        output_confidence_masks=True,
    )

    with mp_vision.ImageSegmenter.create_from_options(options) as segmenter:
        result = segmenter.segment(mp_image)

    mask = None
    conf_masks = getattr(result, "confidence_masks", None)
    if conf_masks and len(conf_masks) >= 2:
        hair_prob = np.asarray(conf_masks[1].numpy_view(), dtype=np.float32)
        if hair_prob.ndim == 3:
            hair_prob = hair_prob[:, :, 0]
        mask = hair_prob > 0.45
    elif getattr(result, "category_mask", None) is not None:
        cat_mask = np.asarray(result.category_mask.numpy_view())
        if cat_mask.ndim == 3:
            cat_mask = cat_mask[:, :, 0]
        mask = cat_mask == 1

    if mask is None:
        raise RuntimeError("ImageSegmenter no devolvió una máscara de cabello válida.")

    mask_u8 = mask.astype(np.uint8) * 255
    if mask_u8.shape[:2] != img_bgr.shape[:2]:
        mask_u8 = cv2.resize(
            mask_u8,
            (img_bgr.shape[1], img_bgr.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    return mask_u8 > 127


def _median_patch_bgr(img_bgr, cx, cy, radius):
    import numpy as np  # Lazy import

    h, w = img_bgr.shape[:2]
    x0 = max(0, int(round(cx)) - radius)
    x1 = min(w, int(round(cx)) + radius + 1)
    y0 = max(0, int(round(cy)) - radius)
    y1 = min(h, int(round(cy)) + radius + 1)
    if x1 <= x0 or y1 <= y0:
        return np.array([40.0, 50.0, 65.0], dtype=np.float32)
    patch = img_bgr[y0:y1, x0:x1].reshape(-1, 3)
    return np.median(patch, axis=0).astype(np.float32)


def _segment_hair_fallback(img_bgr, face_ref):
    """Segmentación ligera de respaldo con OpenCV/NumPy sobre el contorno superior y lateral."""
    import cv2  # Lazy import
    import numpy as np  # Lazy import

    h, w = img_bgr.shape[:2]
    cx = face_ref["center_x"]
    fw = face_ref["face_width"]
    fh = face_ref["face_height"]
    forehead_y = face_ref["forehead_y"]
    chin_y = face_ref["chin_y"]
    brow_y = face_ref["brow_y"]

    patch_r = max(4, int(min(w, h) * 0.025))
    crown_y = max(patch_r, forehead_y - 0.22 * fh)
    hair_seed = _median_patch_bgr(img_bgr, cx, crown_y, patch_r)

    skin_samples = [
        _median_patch_bgr(img_bgr, cx, forehead_y + 0.35 * fh, patch_r),
        _median_patch_bgr(img_bgr, cx - 0.24 * fw, forehead_y + 0.52 * fh, patch_r),
        _median_patch_bgr(img_bgr, cx + 0.24 * fw, forehead_y + 0.52 * fh, patch_r),
    ]
    skin_seed = np.median(np.stack(skin_samples, axis=0), axis=0).astype(np.float32)

    corner_off = max(4, int(min(w, h) * 0.04))
    bg_samples = [
        _median_patch_bgr(img_bgr, corner_off, corner_off, patch_r),
        _median_patch_bgr(img_bgr, w - corner_off - 1, corner_off, patch_r),
    ]
    bg_seed = np.median(np.stack(bg_samples, axis=0), axis=0).astype(np.float32)

    img_f = img_bgr.astype(np.float32)
    dist_hair = np.linalg.norm(img_f - hair_seed, axis=2)
    dist_skin = np.linalg.norm(img_f - skin_seed, axis=2)
    dist_bg = np.linalg.norm(img_f - bg_seed, axis=2)

    # Región candidata superior y lateral alrededor de la cabeza y hombros
    x0 = max(0, int(cx - fw * 1.15))
    x1 = min(w, int(cx + fw * 1.15))
    y0 = 0
    y1 = min(h, int(chin_y + fh * 0.85))
    roi_mask = np.zeros((h, w), dtype=bool)
    roi_mask[y0:y1, x0:x1] = True

    # Excluye el interior del rostro debajo de las cejas
    inner_face = np.zeros((h, w), dtype=bool)
    ix0 = max(0, int(cx - fw * 0.36))
    ix1 = min(w, int(cx + fw * 0.36))
    iy0 = max(0, int(brow_y + 0.06 * fh))
    iy1 = min(h, int(chin_y + 0.05 * fh))
    inner_face[iy0:iy1, ix0:ix1] = True

    hair_color_match = (
        (dist_hair < 58.0)
        & (dist_hair < dist_skin * 0.92 + 6.0)
        & (dist_hair < dist_bg * 0.95 + 6.0)
    )
    raw_mask = (hair_color_match & roi_mask & (~inner_face)).astype(np.uint8) * 255

    kernel_sz = max(3, int(round(min(w, h) * 0.012)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_sz, kernel_sz))
    cleaned = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    keep = np.zeros_like(cleaned)
    crown_band_y = forehead_y + 0.25 * fh
    min_area = max(30.0, float(fw * fh) * 0.012)
    for cnt in contours:
        if cv2.contourArea(cnt) < min_area:
            continue
        _bx, by, _bw, _bh = cv2.boundingRect(cnt)
        if by <= crown_band_y:
            cv2.drawContours(keep, [cnt], -1, 255, thickness=cv2.FILLED)

    if int(np.count_nonzero(keep)) < 25:
        keep = cleaned

    return keep > 127


def extract_dominant_hair_color(img_bgr, hair_mask, face_ref):
    """Calcula la mediana RGB del cabello dentro de la máscara y la convierte a RGB lineal."""
    import numpy as np  # Lazy import

    if hair_mask is not None and int(np.count_nonzero(hair_mask)) >= 25:
        pixels_bgr = img_bgr[hair_mask]
        med_bgr = np.median(pixels_bgr, axis=0) / 255.0
    else:
        patch_r = max(4, int(min(img_bgr.shape[0], img_bgr.shape[1]) * 0.025))
        crown_y = max(patch_r, face_ref["forehead_y"] - 0.22 * face_ref["face_height"])
        med_bgr = _median_patch_bgr(img_bgr, face_ref["center_x"], crown_y, patch_r) / 255.0

    srgb = (float(med_bgr[2]), float(med_bgr[1]), float(med_bgr[0]))
    linear = (_srgb_to_linear(srgb[0]), _srgb_to_linear(srgb[1]), _srgb_to_linear(srgb[2]))
    return linear, srgb


def analyze_hair_geometry(hair_mask, face_ref, img_shape):
    """Estima volumen superior, largo del cabello y tipo de flequillo a partir de la máscara 2D."""
    import numpy as np  # Lazy import

    h, w = img_shape[:2]
    forehead_y = face_ref["forehead_y"]
    brow_y = face_ref["brow_y"]
    ear_y = face_ref["ear_y"]
    chin_y = face_ref["chin_y"]
    cx = face_ref["center_x"]
    fw = max(face_ref["face_width"], 1.0)
    fh = max(face_ref["face_height"], 1.0)

    ys, xs = np.nonzero(hair_mask) if hair_mask is not None else (np.array([]), np.array([]))
    if len(ys) < 25:
        return {
            "top_rise": 0.22,
            "volume_factor": 0.35,
            "volume_label": "medio",
            "length_class": "medium",
            "length_label": "media melena",
            "length_factor": 0.58,
            "width_ratio": 1.18,
            "bangs_coverage": 0.0,
            "bangs_style": "clear",
            "bangs_label": "frente despejada",
            "pixel_count": int(len(ys)),
        }

    top_y = float(np.percentile(ys, 2))
    bottom_y = float(np.percentile(ys, 97))
    x_min = float(np.percentile(xs, 3))
    x_max = float(np.percentile(xs, 97))

    # 1. Altura del volumen superior (pelo pegado vs. voluminoso)
    top_rise = max(0.0, (forehead_y - top_y) / fh)
    volume_factor = max(0.0, min(1.0, (top_rise - 0.12) / 0.48))
    if volume_factor < 0.33:
        volume_label = "pegado"
    elif volume_factor < 0.67:
        volume_label = "medio"
    else:
        volume_label = "voluminoso"

    # 2. Largo del cabello relativo a orejas, mandíbula/mentón y hombros
    short_limit = ear_y + 0.18 * (chin_y - ear_y)
    shoulder_limit = chin_y + 0.36 * fh
    if bottom_y <= short_limit:
        length_class = "short"
        length_label = "corto"
        ratio = max(0.0, min(1.0, (bottom_y - forehead_y) / max(short_limit - forehead_y, 1.0)))
        length_factor = 0.20 + 0.15 * ratio
    elif bottom_y <= shoulder_limit:
        length_class = "medium"
        length_label = "media melena"
        ratio = max(0.0, min(1.0, (bottom_y - short_limit) / max(shoulder_limit - short_limit, 1.0)))
        length_factor = 0.45 + 0.30 * ratio
    else:
        length_class = "long"
        length_label = "largo"
        ratio = max(0.0, min(1.0, (bottom_y - shoulder_limit) / max(0.55 * fh, 1.0)))
        length_factor = 0.85 + 0.50 * ratio

    width_ratio = max(1.0, min(1.8, (x_max - x_min) / fw))

    # 3. Tipo de flequillo / frente (despejada vs. cubierta)
    fx0 = max(0, int(round(cx - 0.35 * fw)))
    fx1 = min(w, int(round(cx + 0.35 * fw)))
    fy0 = max(0, int(round(forehead_y)))
    fy1 = min(h, int(round(max(brow_y, forehead_y + 0.12 * fh))))
    if fx1 > fx0 and fy1 > fy0:
        band = hair_mask[fy0:fy1, fx0:fx1]
        bangs_coverage = float(np.count_nonzero(band)) / float(max(band.size, 1))
    else:
        bangs_coverage = 0.0

    if bangs_coverage >= 0.28:
        bangs_style = "covered"
        bangs_label = "flequillo / frente cubierta"
    else:
        bangs_style = "clear"
        bangs_label = "frente despejada"

    return {
        "top_rise": float(top_rise),
        "volume_factor": float(volume_factor),
        "volume_label": volume_label,
        "length_class": length_class,
        "length_label": length_label,
        "length_factor": float(length_factor),
        "width_ratio": float(width_ratio),
        "bangs_coverage": float(bangs_coverage),
        "bangs_style": bangs_style,
        "bangs_label": bangs_label,
        "pixel_count": int(len(ys)),
    }


def segment_and_analyze_hair(
    img_bgr,
    landmarks_px=None,
    model_path=None,
    trigger_download=True,
    scene=None,
):
    """Paso 1: segmenta cabello en CPU, extrae color dominante y analiza su geometría 2D."""
    face_ref = _resolve_face_reference(img_bgr, landmarks_px=landmarks_px)
    target_model = model_path if model_path is not None else HAIR_SEGMENTER_PATH
    downloading_model = False
    segmentation_source = "fallback_opencv"
    hair_mask = None

    if target_model and os.path.isfile(target_model):
        try:
            hair_mask = _segment_hair_mediapipe(img_bgr, target_model)
            segmentation_source = "mediapipe_hair_segmenter"
        except Exception as exc:
            _LOG.warn("MediaPipe hair segmenter failed; using OpenCV fallback", exc)
            hair_mask = None
    elif trigger_download and target_model == HAIR_SEGMENTER_PATH:
        downloading_model = start_hair_model_download_async(scene=scene)

    if hair_mask is None:
        hair_mask = _segment_hair_fallback(img_bgr, face_ref)

    color_linear, color_srgb = extract_dominant_hair_color(img_bgr, hair_mask, face_ref)
    geometry = analyze_hair_geometry(hair_mask, face_ref, img_bgr.shape)
    geometry.update({
        "color_linear": color_linear,
        "color_srgb": color_srgb,
        "face_ref": face_ref,
        "segmentation_source": segmentation_source,
        "downloading_model": downloading_model,
    })
    return geometry, hair_mask


def _get_group_vertex_indices(obj, group_name):
    vg = obj.vertex_groups.get(group_name)
    if vg is None:
        return []
    vg_idx = vg.index
    return [v.index for v in obj.data.vertices if any(g.group == vg_idx for g in v.groups)]


def _extract_head_metrics_fast(basemesh, head_info=None):
    """Calcula métricas locales de la cabeza usando mathutils puro (sin overhead)."""
    if head_info is not None:
        eye_mid = head_info["eye_mid"]
        neck_xy = head_info["neck_center_xy"]
        head_top_z = float(head_info["head_top_z"])
        neck_z = float(head_info["neck_z"])
        actual_head_h = max(head_top_z - neck_z, 0.05)
        head_center_z = min(
            float(head_info["head_center_z"]),
            head_top_z - max(0.03, actual_head_h * 0.35),
        )
        head_center_z = max(head_center_z, neck_z + actual_head_h * 0.25)
        head_radius = max(float(head_info["head_radius"]), 0.06)
        face_height = max(float(head_info["face_height"]), 0.14)
        return {
            "center": Vector((float(neck_xy[0]), float(eye_mid[1]) + head_radius * 0.45, head_center_z)),
            "eye_mid": Vector((float(eye_mid[0]), float(eye_mid[1]), float(eye_mid[2]))),
            "neck_z": neck_z,
            "head_top_z": head_top_z,
            "head_radius": head_radius,
            "face_height": face_height,
        }

    verts = basemesh.data.vertices
    body_indices = _get_group_vertex_indices(basemesh, "body")
    if not body_indices:
        body_indices = [v.index for v in verts]

    z_min = min(verts[i].co.z for i in body_indices)
    z_max = max(verts[i].co.z for i in body_indices)
    total_h = max(z_max - z_min, 0.1)

    def _group_center(name):
        idxs = _get_group_vertex_indices(basemesh, name)
        if not idxs:
            return None
        acc = Vector((0.0, 0.0, 0.0))
        for idx in idxs:
            acc += verts[idx].co
        return acc / float(len(idxs))

    l_eye = _group_center("joint-l-eye")
    r_eye = _group_center("joint-r-eye")
    neck = _group_center("joint-neck")

    if neck is not None:
        neck_z = float(neck.z)
    elif total_h > 0.65:
        neck_z = z_max - 0.145 * total_h
    else:
        neck_z = z_min + 0.08 * total_h
    actual_head_h = max(z_max - neck_z, 0.05)
    face_height = max(actual_head_h, 0.14)
    head_pts = [verts[i].co for i in body_indices if verts[i].co.z >= neck_z]
    if not head_pts:
        head_pts = [verts[i].co for i in body_indices]

    min_x = min(p.x for p in head_pts)
    max_x = max(p.x for p in head_pts)
    min_y = min(p.y for p in head_pts)
    max_y = max(p.y for p in head_pts)

    head_radius = max((max_x - min_x) * 0.5, (max_y - min_y) * 0.5, 0.06)
    head_center = Vector(((min_x + max_x) * 0.5, (min_y + max_y) * 0.5, neck_z + actual_head_h * 0.50))
    if l_eye is not None and r_eye is not None:
        eye_mid = (l_eye + r_eye) * 0.5
    else:
        eye_mid = Vector((head_center.x, min_y + 0.12 * head_radius, z_max - 0.42 * actual_head_h))

    return {
        "center": head_center,
        "eye_mid": eye_mid,
        "neck_z": float(neck_z),
        "head_top_z": float(z_max),
        "head_radius": float(head_radius),
        "face_height": float(face_height),
    }


def create_hair_material(hair_rgb_linear, mat_name=HAIR_MAT_NAME):
    """Crea o actualiza un material Principled BSDF con color mediano, roughness 0.45 y anisotropía."""
    mat = bpy.data.materials.get(mat_name)
    if mat is None:
        mat = bpy.data.materials.new(name=mat_name)

    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out_node = nodes.new(type='ShaderNodeOutputMaterial')
    out_node.location = (320, 0)
    bsdf = nodes.new(type='ShaderNodeBsdfPrincipled')
    bsdf.location = (0, 0)
    links.new(bsdf.outputs['BSDF'], out_node.inputs['Surface'])

    rgba = (
        max(0.0, min(1.0, float(hair_rgb_linear[0]))),
        max(0.0, min(1.0, float(hair_rgb_linear[1]))),
        max(0.0, min(1.0, float(hair_rgb_linear[2]))),
        1.0,
    )
    if "Base Color" in bsdf.inputs:
        bsdf.inputs["Base Color"].default_value = rgba
    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = 0.45
    if "Anisotropic" in bsdf.inputs:
        bsdf.inputs["Anisotropic"].default_value = 0.65
    if "Anisotropic Rotation" in bsdf.inputs:
        bsdf.inputs["Anisotropic Rotation"].default_value = 0.25
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.55
    elif "Specular" in bsdf.inputs:
        bsdf.inputs["Specular"].default_value = 0.55

    return mat


def _link_object_near_basemesh(context, basemesh, obj):
    cols = getattr(basemesh, "users_collection", None)
    if cols and len(cols) > 0:
        cols[0].objects.link(obj)
    else:
        context.scene.collection.objects.link(obj)


def _remove_existing_hair_objects():
    """Elimina generaciones previas de AI_Hair_* para evitar objetos duplicados."""
    for name in (SCALP_OBJ_NAME, STRANDS_OBJ_NAME, TAPER_OBJ_NAME):
        old_obj = bpy.data.objects.get(name)
        if old_obj is None:
            continue
        old_data = old_obj.data
        data_type = getattr(old_obj, "type", None)
        bpy.data.objects.remove(old_obj, do_unlink=True)
        if old_data is not None and getattr(old_data, "users", 0) == 0:
            if data_type == 'MESH':
                bpy.data.meshes.remove(old_data)
            elif data_type == 'CURVE':
                bpy.data.curves.remove(old_data)


def create_scalp_cap(context, basemesh, head_metrics, hair_material, volume_factor=0.35):
    """Paso 2: duplica el casquete craneal superior en AI_Hair_Scalp con SOLIDIFY y SMOOTH."""
    verts = basemesh.data.vertices
    body_indices = set(_get_group_vertex_indices(basemesh, "body"))
    helper_exclude = set(_get_group_vertex_indices(basemesh, "JointCubes")) | set(
        _get_group_vertex_indices(basemesh, "HelperGeometry")
    )
    if not body_indices:
        body_indices = {v.index for v in verts if v.index not in helper_exclude}

    center = head_metrics["center"]
    eye_mid = head_metrics["eye_mid"]
    radius = head_metrics["head_radius"]
    face_h = head_metrics["face_height"]
    max_radial = radius * 1.35

    scalp_indices = set()
    for idx in body_indices:
        co = verts[idx].co
        radial = math.sqrt((co.x - center.x) ** 2 + (co.y - center.y) ** 2)
        if radial > max_radial:
            continue
        # Frontal (-Y) más alto sobre ojos/frente; nuca (+Y) baja un poco más
        is_front = co.y < center.y
        z_threshold = (
            eye_mid.z + 0.14 * face_h
            if is_front
            else center.z - 0.10 * face_h
        )
        if co.z >= z_threshold:
            scalp_indices.add(idx)

    if len(scalp_indices) < 8:
        helper_hair = set(_get_group_vertex_indices(basemesh, "helper-hair"))
        if helper_hair:
            scalp_indices = helper_hair
        else:
            top_cut = head_metrics["head_top_z"] - 0.35 * face_h
            scalp_indices = {i for i in body_indices if verts[i].co.z >= top_cut}

    old_to_new = {}
    new_verts = []
    new_faces = []
    for poly in basemesh.data.polygons:
        if all(vi in scalp_indices for vi in poly.vertices):
            mapped = []
            for vi in poly.vertices:
                if vi not in old_to_new:
                    old_to_new[vi] = len(new_verts)
                    co = verts[vi].co
                    new_verts.append((co.x, co.y, co.z))
                mapped.append(old_to_new[vi])
            new_faces.append(tuple(mapped))

    if not new_faces:
        return None

    scalp_mesh = bpy.data.meshes.new(SCALP_OBJ_NAME)
    scalp_mesh.from_pydata(new_verts, [], new_faces)
    for poly in scalp_mesh.polygons:
        poly.use_smooth = True
    scalp_mesh.update()

    scalp_obj = bpy.data.objects.new(SCALP_OBJ_NAME, scalp_mesh)
    scalp_obj.matrix_world = basemesh.matrix_world.copy()
    _link_object_near_basemesh(context, basemesh, scalp_obj)

    solidify = scalp_obj.modifiers.new("AI_Hair_Solidify", 'SOLIDIFY')
    solidify.thickness = 0.003
    solidify.offset = 1.0
    if hasattr(solidify, "use_even_offset"):
        solidify.use_even_offset = True

    smooth = scalp_obj.modifiers.new("AI_Hair_Smooth", 'SMOOTH')
    smooth.factor = 0.5
    smooth.iterations = 3 + (1 if volume_factor > 0.65 else 0)

    scalp_obj.data.materials.clear()
    scalp_obj.data.materials.append(hair_material)
    return scalp_obj


def _build_head_bvh(basemesh, head_metrics):
    """Construye un BVHTree rápido en espacio local restringido a cabeza/cuello/hombros."""
    verts = basemesh.data.vertices
    body_indices = set(_get_group_vertex_indices(basemesh, "body"))
    helper_exclude = set(_get_group_vertex_indices(basemesh, "JointCubes")) | set(
        _get_group_vertex_indices(basemesh, "HelperGeometry")
    )
    if not body_indices:
        body_indices = {v.index for v in verts if v.index not in helper_exclude}

    z_cut = head_metrics["neck_z"] - 0.55 * head_metrics["face_height"]
    local_map = {}
    bvh_verts = []
    bvh_polys = []

    for poly in basemesh.data.polygons:
        if not all(vi in body_indices for vi in poly.vertices):
            continue
        if max(verts[vi].co.z for vi in poly.vertices) < z_cut:
            continue
        mapped = []
        for vi in poly.vertices:
            if vi not in local_map:
                local_map[vi] = len(bvh_verts)
                bvh_verts.append(verts[vi].co.copy())
            mapped.append(local_map[vi])
        bvh_polys.append(tuple(mapped))

    if not bvh_polys:
        return None
    return BVHTree.FromPolygons(bvh_verts, bvh_polys)


def _push_outside_head(pt, head_center, bvh, clearance):
    """Proyecta un punto fuera del cráneo usando BVHTree para evitar penetraciones."""
    if bvh is None:
        return pt

    loc, normal, _face_idx, _dist = bvh.find_nearest(pt)
    if loc is None:
        return pt

    surface_outward = loc - head_center
    if surface_outward.length <= 1e-6:
        surface_outward = pt - head_center

    if normal is not None and normal.length > 1e-6:
        out_normal = normal.normalized()
    else:
        out_normal = surface_outward.normalized()

    if surface_outward.length > 1e-6 and out_normal.dot(surface_outward) < 0.0:
        out_normal = -out_normal

    signed_dist = (pt - loc).dot(out_normal)
    if signed_dist < clearance:
        return loc + out_normal * clearance
    return pt


def _create_taper_curve(context, basemesh):
    """Crea la curva de afilado (Taper Object): raíz ancha y punta fina."""
    taper_data = bpy.data.curves.new(name=TAPER_OBJ_NAME, type='CURVE')
    taper_data.dimensions = '2D'
    spline = taper_data.splines.new('BEZIER')
    spline.bezier_points.add(2)

    taper_pts = (
        (0.0, 0.95, 0.0),
        (0.5, 0.72, 0.0),
        (1.0, 0.08, 0.0),
    )
    for bp, coords in zip(spline.bezier_points, taper_pts):
        bp.co = Vector(coords)
        bp.handle_left_type = 'AUTO'
        bp.handle_right_type = 'AUTO'

    taper_obj = bpy.data.objects.new(TAPER_OBJ_NAME, taper_data)
    taper_obj.matrix_world = basemesh.matrix_world.copy()
    taper_obj.hide_viewport = True
    taper_obj.hide_render = True
    _link_object_near_basemesh(context, basemesh, taper_obj)
    return taper_obj


def create_hair_strands(
    context,
    basemesh,
    head_metrics,
    analysis,
    hair_material,
    strand_count=60,
    strand_thickness=0.012,
    seed=42,
):
    """Paso 3: genera mechones 3D procedurales con curvas Bézier y BVHTree anti-penetración."""
    count = max(20, min(120, int(strand_count)))
    thickness = max(0.003, min(0.030, float(strand_thickness)))
    rng = random.Random(seed)

    center = head_metrics["center"]
    eye_mid = head_metrics["eye_mid"]
    radius = head_metrics["head_radius"]
    face_h = head_metrics["face_height"]
    top_z = head_metrics["head_top_z"]

    volume_factor = float(analysis.get("volume_factor", 0.35))
    length_class = str(analysis.get("length_class", "medium"))
    length_factor = float(analysis.get("length_factor", 0.58))
    width_ratio = float(analysis.get("width_ratio", 1.18))
    bangs_style = str(analysis.get("bangs_style", "clear"))

    bvh = _build_head_bvh(basemesh, head_metrics)
    taper_obj = _create_taper_curve(context, basemesh)

    curve_data = bpy.data.curves.new(name=STRANDS_OBJ_NAME, type='CURVE')
    curve_data.dimensions = '3D'
    curve_data.resolution_u = 6
    curve_data.bevel_depth = thickness
    curve_data.bevel_resolution = 3
    if hasattr(curve_data, "use_fill_caps"):
        curve_data.use_fill_caps = True
    curve_data.taper_object = taper_obj

    clearance = max(0.004, thickness * 0.55)
    volume_lift = 0.003 + 0.018 * volume_factor
    side_spread = 1.0 + (width_ratio - 1.0) * 0.45

    base_drop = face_h * (0.45 + 0.95 * length_factor)
    if length_class == "short":
        base_drop = min(base_drop, face_h * 0.65)
    elif length_class == "long":
        base_drop = max(base_drop, face_h * 1.18)

    n_ctrl = 6
    for i in range(count):
        # Distribución de raíces en espiral áurea sobre la coronilla
        u = (i + 0.5) / float(count)
        theta = i * _GOLDEN_ANGLE + rng.uniform(-0.08, 0.08)
        polar = math.sqrt(u) * math.radians(66.0)

        # En MPFB 2: -Y es el frente (rostro), +Y es la nuca, Z arriba
        dir_vec = Vector((
            math.sin(polar) * math.sin(theta),
            math.sin(polar) * math.cos(theta),
            math.cos(polar),
        ))
        probe = center + dir_vec * (radius * 1.65)
        root_loc = _push_outside_head(probe, center, bvh, volume_lift)
        if root_loc.z > top_z + volume_lift + 0.03:
            root_loc.z = top_z + volume_lift

        frontness = -math.cos(theta)  # +1 frente (-Y), -1 nuca (+Y)
        is_bang_strand = frontness > 0.45

        flow_theta = theta
        strand_drop = base_drop * rng.uniform(0.86, 1.12)
        if is_bang_strand:
            if bangs_style == "covered":
                # Flequillo cayendo suavemente sobre la frente sin tapar ojos
                strand_drop = min(strand_drop, max(0.05, (root_loc.z - eye_mid.z) * 0.90))
            else:
                # Frente despejada: abre el mechón hacia la sien más cercana
                side_sign = 1.0 if math.sin(theta) >= 0.0 else -1.0
                flow_theta = side_sign * math.radians(rng.uniform(70.0, 108.0))
                strand_drop *= 0.92

        out_dir = Vector((math.sin(flow_theta), math.cos(flow_theta), 0.0))
        tan_dir = Vector((-out_dir.y, out_dir.x, 0.0))
        wave_amp = rng.uniform(0.002, 0.010) * (0.6 + 0.5 * length_factor)
        wave_freq = rng.uniform(1.6, 2.8)
        wave_phase = rng.uniform(0.0, math.tau)
        radius_var = rng.uniform(0.78, 1.25)

        spline = curve_data.splines.new('BEZIER')
        spline.bezier_points.add(n_ctrl - 1)

        for k in range(n_ctrl):
            t = k / float(n_ctrl - 1)
            # Trayectoria de raíz -> volumen superior -> contorno lateral/trasero -> caída
            arch_lift = math.sin(t * math.pi) * volume_lift * 0.85
            radial_push = radius * (0.98 + 0.24 * side_spread * math.sin(t * math.pi * 0.82))
            if is_bang_strand and bangs_style == "covered":
                radial_push = radius * (0.96 + 0.14 * math.sin(t * math.pi))

            drop_curve = strand_drop * (t ** 1.38)
            sway = math.sin(t * math.pi * wave_freq + wave_phase) * wave_amp * t

            xy_base = Vector((center.x, center.y, 0.0)) + out_dir * (radial_push * (0.35 + 0.65 * math.sqrt(t)))
            pt = Vector((
                xy_base.x + tan_dir.x * sway,
                xy_base.y + tan_dir.y * sway,
                root_loc.z + arch_lift - drop_curve,
            ))
            if k == 0:
                pt = root_loc.copy()
            else:
                pt = _push_outside_head(pt, center, bvh, clearance + arch_lift * 0.25)

            bp = spline.bezier_points[k]
            bp.co = pt
            bp.radius = radius_var
            bp.handle_left_type = 'AUTO'
            bp.handle_right_type = 'AUTO'

    strands_obj = bpy.data.objects.new(STRANDS_OBJ_NAME, curve_data)
    strands_obj.matrix_world = basemesh.matrix_world.copy()
    _link_object_near_basemesh(context, basemesh, strands_obj)

    strands_obj.data.materials.clear()
    strands_obj.data.materials.append(hair_material)
    return strands_obj, taper_obj


def _find_head_bone_name(rig):
    """Localiza el hueso de la cabeza según la convención del esqueleto (default, Rigify, Mixamo...)."""
    bones = getattr(rig.data, "bones", None)
    if bones is None:
        return None
    for candidate in _HEAD_BONE_CANDIDATES:
        if candidate in bones:
            return candidate
    for bone in bones:
        if "head" in bone.name.lower():
            return bone.name
    return None


def _compute_bone_parent_inverse(rig, bone_name):
    """Calcula matrix_parent_inverse respecto a la punta (tail) del hueso en Blender."""
    pose = getattr(rig, "pose", None)
    pose_bone = pose.bones.get(bone_name) if pose is not None else None
    bone = rig.data.bones.get(bone_name)
    if bone is None:
        return rig.matrix_world.inverted()

    bone_mat = pose_bone.matrix if pose_bone is not None else bone.matrix_local
    bone_length = float(getattr(bone, "length", 0.0))
    tail_world = rig.matrix_world @ bone_mat @ Matrix.Translation((0.0, bone_length, 0.0))
    return tail_world.inverted()


def parent_hair_to_head_bone(basemesh, objects):
    """Paso 4: emparenta scalp/strands/taper al hueso de cabeza (parent_type='BONE') preservando transform."""
    rig = ObjectService.find_object_of_type_amongst_nearest_relatives(basemesh, "Skeleton")
    head_bone = _find_head_bone_name(rig) if rig is not None else None

    for obj in objects:
        if obj is None:
            continue
        world_mat = obj.matrix_world.copy()
        if rig is not None and head_bone is not None:
            obj.parent = rig
            obj.parent_type = 'BONE'
            obj.parent_bone = head_bone
            obj.matrix_parent_inverse = _compute_bone_parent_inverse(rig, head_bone)
        elif rig is not None:
            obj.parent = rig
            obj.parent_type = 'OBJECT'
            obj.parent_bone = ""
            obj.matrix_parent_inverse = rig.matrix_world.inverted()
        else:
            obj.parent = basemesh
            obj.parent_type = 'OBJECT'
            obj.parent_bone = ""
            obj.matrix_parent_inverse = basemesh.matrix_world.inverted()
        obj.matrix_world = world_mat

    return head_bone


def generate_3d_hair_from_photo(
    context,
    basemesh,
    image_path,
    strand_count=60,
    strand_thickness=0.012,
    use_color_override=False,
    color_override=None,
    img_bgr=None,
    landmarks_px=None,
    head_info=None,
    scene=None,
):
    """Ejecuta el pipeline completo de cabello 3D (segmentación, casquete, mechones y emparentamiento)."""
    t0 = time.perf_counter()

    if img_bgr is None:
        import cv2  # Lazy import

        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            raise ValueError("OpenCV no pudo leer la fotografía seleccionada.")

    analysis, _hair_mask = segment_and_analyze_hair(
        img_bgr,
        landmarks_px=landmarks_px,
        trigger_download=True,
        scene=scene,
    )

    if use_color_override and color_override is not None:
        hair_rgb = (float(color_override[0]), float(color_override[1]), float(color_override[2]))
    else:
        hair_rgb = analysis["color_linear"]

    head_metrics = _extract_head_metrics_fast(basemesh, head_info=head_info)
    _remove_existing_hair_objects()

    hair_mat = create_hair_material(hair_rgb)
    scalp_obj = create_scalp_cap(
        context, basemesh, head_metrics, hair_mat, volume_factor=analysis["volume_factor"]
    )
    strands_obj, taper_obj = create_hair_strands(
        context,
        basemesh,
        head_metrics,
        analysis,
        hair_mat,
        strand_count=strand_count,
        strand_thickness=strand_thickness,
    )
    head_bone = parent_hair_to_head_bone(basemesh, (scalp_obj, strands_obj, taper_obj))

    if hasattr(context, "view_layer") and context.view_layer is not None:
        context.view_layer.update()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "scalp_obj": scalp_obj,
        "strands_obj": strands_obj,
        "taper_obj": taper_obj,
        "analysis": analysis,
        "head_bone": head_bone,
        "elapsed_ms": elapsed_ms,
        "downloading_model": bool(analysis.get("downloading_model", False)),
    }


def _resolve_abs_image_path(scene):
    raw_path = str(AI_HEADSHOT_PROPERTIES.get_value("image_path", "", entity_reference=scene) or "").strip()
    if not raw_path:
        return ""
    if hasattr(bpy, "path") and hasattr(bpy.path, "abspath"):
        return bpy.path.abspath(raw_path)
    return raw_path


class MPFB_OT_GenerateHairOperator(MpfbOperator):
    """Genera casquete base y mechones Bézier 3D en CPU a partir de la foto frontal."""

    bl_idname = "mpfb.generate_hair"
    bl_label = "Generar Cabello desde Foto"
    bl_description = (
        "Segmenta el cabello en CPU (MediaPipe ImageSegmenter o respaldo OpenCV), "
        "crea AI_Hair_Scalp y mechones Bézier 3D AI_Hair_Strands y los emparenta al hueso de la cabeza"
    )
    bl_options = {'REGISTER', 'UNDO'}

    def get_logger(self):
        return _LOG

    @classmethod
    def poll(cls, context):
        _LOG.enter()
        if context is None or getattr(context, "active_object", None) is None:
            return False
        scene = getattr(context, "scene", None)
        if scene is None:
            return False
        has_basemesh = (
            ObjectService.find_object_of_type_amongst_nearest_relatives(
                context.active_object, "Basemesh"
            )
            is not None
        )
        if not has_basemesh:
            return False
        image_path = _resolve_abs_image_path(scene)
        return bool(image_path and os.path.isfile(image_path))

    def hardened_execute(self, context):
        _LOG.enter()
        scene = context.scene

        basemesh = ObjectService.find_object_of_type_amongst_nearest_relatives(
            context.active_object, "Basemesh"
        )
        if basemesh is None:
            msg = "Selecciona un personaje MPFB 2 válido (basemesh o su rig)."
            AI_HEADSHOT_PROPERTIES.set_value("last_error", msg, entity_reference=scene)
            self.report({'ERROR'}, msg)
            return {'CANCELLED'}

        image_path = _resolve_abs_image_path(scene)
        if not image_path or not os.path.isfile(image_path):
            msg = "Selecciona una fotografía frontal válida en disco."
            AI_HEADSHOT_PROPERTIES.set_value("last_error", msg, entity_reference=scene)
            self.report({'ERROR'}, msg)
            return {'CANCELLED'}

        strand_count = int(AI_HEADSHOT_PROPERTIES.get_value("hair_density", 60, entity_reference=scene))
        strand_thickness = float(AI_HEADSHOT_PROPERTIES.get_value("hair_thickness", 0.012, entity_reference=scene))
        use_override = bool(AI_HEADSHOT_PROPERTIES.get_value("hair_use_color_override", False, entity_reference=scene))
        color_override = AI_HEADSHOT_PROPERTIES.get_value("hair_color_override", (0.12, 0.08, 0.05), entity_reference=scene)

        try:
            AI_HEADSHOT_PROPERTIES.set_value("last_error", "", entity_reference=scene)
            AI_HEADSHOT_PROPERTIES.set_value("status", "Generando cabello 3D (CPU)...", entity_reference=scene)

            result = generate_3d_hair_from_photo(
                context=context,
                basemesh=basemesh,
                image_path=image_path,
                strand_count=strand_count,
                strand_thickness=strand_thickness,
                use_color_override=use_override,
                color_override=color_override,
                scene=scene,
            )

            info = result["analysis"]
            bone_txt = result["head_bone"] or "sin hueso de cabeza"
            summary = (
                f"Cabello 3D listo ({info['length_label']}, volumen {info['volume_label']}, "
                f"{info['bangs_label']}, {strand_count} mechones, hueso: {bone_txt}, "
                f"{result['elapsed_ms']:.0f} ms)"
            )
            if result["downloading_model"]:
                summary += " | descargando hair_segmenter.tflite en segundo plano"

            AI_HEADSHOT_PROPERTIES.set_value("status", summary, entity_reference=scene)
            self.report({'INFO'}, summary)
            return {'FINISHED'}
        except Exception as exc:
            _LOG.error("3D hair generation failed", exc)
            AI_HEADSHOT_PROPERTIES.set_value("status", "Error al generar cabello 3D", entity_reference=scene)
            AI_HEADSHOT_PROPERTIES.set_value("last_error", str(exc), entity_reference=scene)
            self.report({'ERROR'}, f"Error al generar cabello 3D: {exc}")
            return {'CANCELLED'}


ClassManager.add_class(MPFB_OT_GenerateHairOperator)
