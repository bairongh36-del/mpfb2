"""Operadores asíncronos de generación 3D con IA (Meshy API y Tripo API) usando solo stdlib."""

import base64
import json
import mimetypes
import os
import socket
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid

import bpy

from .... import ClassManager
from ....services import LogService
from ....services import ObjectService
from ...mpfboperator import MpfbOperator

_LOG = LogService.get_logger("ai_generator.operators.generate_3d")

_MESHY_BASE_URL = "https://api.meshy.ai/openapi"
_TRIPO_BASE_URL = "https://api.tripo3d.ai/v2/openapi"
_POLL_INTERVAL_SECONDS = 3.0
_MAX_POLL_SECONDS = 600.0
_TIMER_INTERVAL_SECONDS = 0.3
_MAX_PROMPT_LENGTH = 800
_MAX_IMAGE_BYTES = 20 * 1024 * 1024
_SUPPORTED_IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
_USER_AGENT = "MPFB2-AI-Generator/1.0"

_CHARACTER_POSE_SUFFIX = (
    ", full body humanoid character in neutral A-pose, arms slightly apart, "
    "standing straight, symmetrical, clean anatomy"
)
_POSE_KEYWORDS = ("t-pose", "t pose", "a-pose", "a pose")

_STATE_LOCK = threading.Lock()
_CANCEL_EVENT = threading.Event()
_JOB_STATE = {
    "running": False,
    "status_text": "En espera",
    "progress": 0,
    "error_message": "",
    "downloaded_glb_path": "",
    "asset_type": "CHARACTER",
    "provider": "MESHY",
    "scene_name": "",
    "pending_import": False,
    "completed": False,
    "dirty": False,
    "timer_registered": False,
}


class AiGeneratorApiError(RuntimeError):
    """Error controlado para fallos HTTP, de red o de la tarea remota."""

    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


def is_generation_running():
    """Indica de forma segura entre hilos si hay una generación en curso."""
    with _STATE_LOCK:
        return bool(_JOB_STATE["running"])


def get_job_state_snapshot():
    """Devuelve una copia del estado actual del trabajo asíncrono."""
    with _STATE_LOCK:
        return dict(_JOB_STATE)


def _update_job_state(**updates):
    """Actualiza campos del estado compartido de forma segura entre hilos."""
    with _STATE_LOCK:
        _JOB_STATE.update(updates)
        _JOB_STATE["dirty"] = True


def _tag_view3d_redraw():
    """Solicita redibujado de las áreas VIEW_3D en el hilo principal."""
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


def _sync_scene_properties(scene, status_text, progress, is_generating, last_error):
    """Sincroniza el estado de la tarea en bpy.types.Scene (solo hilo principal)."""
    if scene is None:
        return
    from ..ai_generator_properties import AI_GENERATOR_PROPERTIES

    AI_GENERATOR_PROPERTIES.set_value("status", str(status_text), entity_reference=scene)
    AI_GENERATOR_PROPERTIES.set_value("progress", max(0, min(100, int(progress))), entity_reference=scene)
    AI_GENERATOR_PROPERTIES.set_value("is_generating", bool(is_generating), entity_reference=scene)
    AI_GENERATOR_PROPERTIES.set_value("last_error", str(last_error), entity_reference=scene)


def cancel_active_generation(scene=None):
    """Cancela la generación activa, desregistra el timer y limpia el estado."""
    _CANCEL_EVENT.set()
    with _STATE_LOCK:
        _JOB_STATE["running"] = False
        _JOB_STATE["pending_import"] = False
        _JOB_STATE["completed"] = True
        _JOB_STATE["status_text"] = "Generación cancelada"
        _JOB_STATE["progress"] = 0
        _JOB_STATE["error_message"] = ""
        _JOB_STATE["downloaded_glb_path"] = ""
        _JOB_STATE["dirty"] = False
        _JOB_STATE["timer_registered"] = False

    timers = getattr(bpy.app, "timers", None)
    if timers is not None:
        try:
            if timers.is_registered(_poll_job_state_timer):
                timers.unregister(_poll_job_state_timer)
        except Exception as exc:
            _LOG.debug("Could not unregister AI generator timer", exc)

    if scene is not None:
        _sync_scene_properties(scene, "Generación cancelada", 0, False, "")
        _tag_view3d_redraw()


def build_enhanced_prompt(raw_prompt, asset_type):
    """Añade palabras clave de pose en A/T para personajes si no están presentes."""
    cleaned = str(raw_prompt or "").strip()
    if asset_type != "CHARACTER" or not cleaned:
        return cleaned[:_MAX_PROMPT_LENGTH].rstrip()

    lowered = cleaned.lower()
    if any(keyword in lowered for keyword in _POSE_KEYWORDS):
        return cleaned[:_MAX_PROMPT_LENGTH].rstrip()

    max_base = _MAX_PROMPT_LENGTH - len(_CHARACTER_POSE_SUFFIX)
    if len(cleaned) > max_base:
        cleaned = cleaned[:max_base].rstrip(" ,")
    return cleaned + _CHARACTER_POSE_SUFFIX


def _extract_error_detail(body_text):
    """Extrae un mensaje legible desde una respuesta JSON o texto plano."""
    if not body_text:
        return ""
    try:
        parsed = json.loads(body_text)
        if isinstance(parsed, dict):
            for key in ("message", "error", "detail", "msg"):
                val = parsed.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
                if isinstance(val, dict):
                    nested = val.get("message") or val.get("detail")
                    if isinstance(nested, str) and nested.strip():
                        return nested.strip()
    except (ValueError, TypeError):
        pass
    return str(body_text).strip()[:200]


def _format_http_error(provider_label, status_code, body_text):
    """Traduce códigos HTTP comunes a mensajes claros en español."""
    detail = _extract_error_detail(body_text)
    if status_code in (401, 403):
        msg = f"{provider_label}: API Key inválida o sin permisos (HTTP {status_code})."
    elif status_code == 402:
        msg = f"{provider_label}: Créditos insuficientes en la cuenta (HTTP 402)."
    elif status_code == 404:
        msg = f"{provider_label}: Endpoint o tarea no encontrada (HTTP 404)."
    elif status_code == 429:
        msg = f"{provider_label}: Límite de peticiones alcanzado; espera e intenta de nuevo (HTTP 429)."
    elif status_code in (400, 422):
        msg = f"{provider_label}: Solicitud inválida (HTTP {status_code})."
    elif status_code >= 500:
        msg = f"{provider_label}: Error interno del servidor (HTTP {status_code})."
    else:
        msg = f"{provider_label}: Error HTTP {status_code}."

    if detail:
        msg = f"{msg} Detalle: {detail}"
    return msg


def _http_json_request(
    url,
    provider_label,
    api_key,
    method="GET",
    payload=None,
    raw_body=None,
    content_type="application/json",
    timeout=30,
):
    """Ejecuta una petición HTTP REST usando solo urllib y devuelve JSON parseado."""
    headers = {
        "User-Agent": _USER_AGENT,
        "Accept": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    data = raw_body
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    elif raw_body is not None:
        headers["Content-Type"] = content_type

    request = urllib.request.Request(url, data=data, headers=headers, method=method)

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body_bytes = response.read()
    except urllib.error.HTTPError as exc:
        try:
            err_body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            err_body = ""
        raise AiGeneratorApiError(
            _format_http_error(provider_label, exc.code, err_body),
            status_code=exc.code,
        ) from exc
    except (socket.timeout, TimeoutError) as exc:
        raise AiGeneratorApiError(
            f"{provider_label}: Tiempo de espera agotado al conectar con la API."
        ) from exc
    except urllib.error.URLError as exc:
        raise AiGeneratorApiError(
            f"{provider_label}: Error de red al conectar con la API ({exc.reason})."
        ) from exc

    body_text = body_bytes.decode("utf-8", errors="replace") if body_bytes else ""
    if not body_text.strip():
        return {}
    try:
        return json.loads(body_text)
    except (ValueError, json.JSONDecodeError) as exc:
        raise AiGeneratorApiError(
            f"{provider_label}: La respuesta de la API no es un JSON válido."
        ) from exc


def _resolve_image_mime_and_ext(file_path):
    """Obtiene el tipo MIME y la extensión normalizada para una imagen local o URL."""
    clean_path = str(file_path or "").split("?", 1)[0]
    ext = os.path.splitext(clean_path)[1].lower()
    if ext not in _SUPPORTED_IMAGE_EXTENSIONS:
        raise AiGeneratorApiError(
            "Formato de imagen no soportado. Usa PNG, JPG, JPEG o WebP."
        )
    mime_type, _ = mimetypes.guess_type(clean_path)
    if not mime_type:
        mime_map = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
        }
        mime_type = mime_map[ext]
    normalized_ext = "jpeg" if ext == ".jpg" else ext.lstrip(".")
    return mime_type, normalized_ext


def _encode_image_data_uri(file_path):
    """Codifica una imagen local como Data URI base64 (máximo 20 MB)."""
    mime_type, _ = _resolve_image_mime_and_ext(file_path)
    file_size = os.path.getsize(file_path)
    if file_size <= 0:
        raise AiGeneratorApiError("El archivo de imagen está vacío.")
    if file_size > _MAX_IMAGE_BYTES:
        raise AiGeneratorApiError("La imagen supera el tamaño máximo permitido de 20 MB.")

    with open(file_path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def _build_multipart_image_body(file_path):
    """Construye un cuerpo multipart/form-data en Python puro para subir una imagen."""
    mime_type, _ = _resolve_image_mime_and_ext(file_path)
    file_size = os.path.getsize(file_path)
    if file_size <= 0:
        raise AiGeneratorApiError("El archivo de imagen está vacío.")
    if file_size > _MAX_IMAGE_BYTES:
        raise AiGeneratorApiError("La imagen supera el tamaño máximo permitido de 20 MB.")

    filename = os.path.basename(file_path)
    boundary = f"----MPFBAiGen{uuid.uuid4().hex}"
    with open(file_path, "rb") as image_file:
        image_bytes = image_file.read()

    parts = [
        f"--{boundary}\r\n".encode("utf-8"),
        (
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            f"Content-Type: {mime_type}\r\n\r\n"
        ).encode("utf-8"),
        image_bytes,
        f"\r\n--{boundary}--\r\n".encode("utf-8"),
    ]
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _download_glb_file(glb_url, provider, asset_type, timeout=120):
    """Descarga el archivo .glb en tempfile.gettempdir() sin enviar cabecera Authorization."""
    if not glb_url:
        raise AiGeneratorApiError("La API finalizó sin devolver una URL de descarga GLB.")

    filename = f"mpfb_ai_{provider.lower()}_{asset_type.lower()}_{uuid.uuid4().hex[:12]}.glb"
    target_path = os.path.join(tempfile.gettempdir(), filename)
    request = urllib.request.Request(
        glb_url,
        headers={"User-Agent": _USER_AGENT},
        method="GET",
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            with open(target_path, "wb") as out_file:
                while True:
                    if _CANCEL_EVENT.is_set():
                        raise AiGeneratorApiError("Descarga cancelada por el usuario.")
                    chunk = response.read(65536)
                    if not chunk:
                        break
                    out_file.write(chunk)
    except urllib.error.HTTPError as exc:
        _safe_remove_file(target_path)
        raise AiGeneratorApiError(
            f"Error al descargar el modelo GLB (HTTP {exc.code}).",
            status_code=exc.code,
        ) from exc
    except (socket.timeout, TimeoutError) as exc:
        _safe_remove_file(target_path)
        raise AiGeneratorApiError(
            "Tiempo de espera agotado al descargar el modelo GLB."
        ) from exc
    except urllib.error.URLError as exc:
        _safe_remove_file(target_path)
        raise AiGeneratorApiError(
            f"Error de red al descargar el modelo GLB ({exc.reason})."
        ) from exc
    except Exception:
        _safe_remove_file(target_path)
        raise

    if not os.path.isfile(target_path) or os.path.getsize(target_path) <= 0:
        _safe_remove_file(target_path)
        raise AiGeneratorApiError("El archivo GLB descargado está vacío.")

    return target_path


def _safe_remove_file(path):
    """Elimina un archivo temporal ignorando errores si ya no existe."""
    try:
        if path and os.path.exists(path):
            os.remove(path)
    except OSError:
        pass


def _extract_meshy_glb_url(task_data):
    """Extrae la URL GLB tanto de respuestas Meshy v2 (output.model_urls) como v1 (model_urls)."""
    output = task_data.get("output")
    if isinstance(output, dict):
        output_urls = output.get("model_urls")
        if isinstance(output_urls, dict) and isinstance(output_urls.get("glb"), str):
            return output_urls["glb"]
    model_urls = task_data.get("model_urls")
    if isinstance(model_urls, dict) and isinstance(model_urls.get("glb"), str):
        return model_urls["glb"]
    return None


def _run_meshy_job(api_key, mode, enhanced_prompt, image_source, asset_type):
    """Crea, hace polling y descarga un modelo GLB desde Meshy API."""
    _update_job_state(status_text="Enviando tarea a Meshy AI...", progress=5)

    if mode == "TEXT_TO_3D":
        create_url = f"{_MESHY_BASE_URL}/v2/text-to-3d"
        payload = {
            "prompt": enhanced_prompt,
            "should_texture": True,
            "texture_model": "meshy-7",
        }
        poll_path = "v2/text-to-3d"
    else:
        create_url = f"{_MESHY_BASE_URL}/v1/image-to-3d"
        if image_source.startswith(("http://", "https://")):
            image_value = image_source
        else:
            image_value = _encode_image_data_uri(image_source)
        payload = {
            "image_url": image_value,
            "should_texture": True,
        }
        poll_path = "v1/image-to-3d"

    create_resp = _http_json_request(
        create_url,
        "Meshy AI",
        api_key,
        method="POST",
        payload=payload,
        timeout=60,
    )
    task_id = create_resp.get("result") or create_resp.get("id")
    if not task_id:
        raise AiGeneratorApiError("Meshy AI: No se recibió un ID de tarea válido.")

    poll_url = f"{_MESHY_BASE_URL}/{poll_path}/{task_id}"
    used_tasks_fallback = False
    deadline = time.monotonic() + _MAX_POLL_SECONDS

    while not _CANCEL_EVENT.is_set():
        if time.monotonic() > deadline:
            raise AiGeneratorApiError(
                "Meshy AI: Tiempo máximo de espera excedido durante la generación."
            )

        try:
            task_data = _http_json_request(poll_url, "Meshy AI", api_key, method="GET", timeout=30)
        except AiGeneratorApiError as exc:
            if exc.status_code == 404 and mode == "TEXT_TO_3D" and not used_tasks_fallback:
                used_tasks_fallback = True
                poll_url = f"{_MESHY_BASE_URL}/v2/tasks/{task_id}"
                task_data = _http_json_request(poll_url, "Meshy AI", api_key, method="GET", timeout=30)
            else:
                raise

        status = str(task_data.get("status", "")).upper()
        try:
            progress = int(task_data.get("progress", 0) or 0)
        except (ValueError, TypeError):
            progress = 0

        if status == "SUCCEEDED":
            glb_url = _extract_meshy_glb_url(task_data)
            if not glb_url:
                raise AiGeneratorApiError("Meshy AI: La tarea terminó sin URL de archivo GLB.")
            _update_job_state(status_text="Descargando modelo GLB...", progress=95)
            return _download_glb_file(glb_url, "MESHY", asset_type)

        if status in ("FAILED", "EXPIRED", "CANCELED", "CANCELLED"):
            err_info = task_data.get("task_error")
            if isinstance(err_info, dict) and err_info.get("message"):
                reason = err_info["message"]
            else:
                reason = task_data.get("message") or status
            raise AiGeneratorApiError(f"Meshy AI: La generación falló ({reason}).")

        _update_job_state(
            status_text=f"Generando malla ({progress}%)...",
            progress=max(5, min(90, progress)),
        )
        _CANCEL_EVENT.wait(_POLL_INTERVAL_SECONDS)

    return None


def _extract_tripo_glb_url(task_data):
    """Extrae la URL GLB desde el objeto output de Tripo API."""
    output = task_data.get("output")
    if not isinstance(output, dict):
        return None
    for key in ("pbr_model", "model", "model_url", "base_model"):
        url = output.get(key)
        if isinstance(url, str) and url.strip():
            return url.strip()
    return None


def _run_tripo_job(api_key, mode, enhanced_prompt, image_source, asset_type):
    """Crea, hace polling y descarga un modelo GLB desde Tripo API."""
    _update_job_state(status_text="Enviando tarea a Tripo 3D...", progress=5)

    if mode == "TEXT_TO_3D":
        payload = {
            "type": "text_to_model",
            "prompt": enhanced_prompt,
        }
    else:
        _, ext = _resolve_image_mime_and_ext(image_source)
        if image_source.startswith(("http://", "https://")):
            file_spec = {"type": ext, "url": image_source}
        else:
            _update_job_state(status_text="Subiendo imagen a Tripo 3D...", progress=10)
            body, content_type = _build_multipart_image_body(image_source)
            upload_resp = _http_json_request(
                f"{_TRIPO_BASE_URL}/upload",
                "Tripo 3D",
                api_key,
                method="POST",
                raw_body=body,
                content_type=content_type,
                timeout=60,
            )
            upload_data = upload_resp.get("data") if isinstance(upload_resp.get("data"), dict) else upload_resp
            token = upload_data.get("image_token") or upload_data.get("file_token")
            if not token:
                raise AiGeneratorApiError("Tripo 3D: No se recibió token de imagen al subir el archivo.")
            file_spec = {"type": ext, "file_token": token}

        payload = {
            "type": "image_to_model",
            "file": file_spec,
        }

    create_resp = _http_json_request(
        f"{_TRIPO_BASE_URL}/task",
        "Tripo 3D",
        api_key,
        method="POST",
        payload=payload,
        timeout=60,
    )
    create_data = create_resp.get("data") if isinstance(create_resp.get("data"), dict) else create_resp
    task_id = create_data.get("task_id") or create_resp.get("task_id")
    if not task_id:
        raise AiGeneratorApiError("Tripo 3D: No se recibió un task_id válido.")

    poll_url = f"{_TRIPO_BASE_URL}/task/{task_id}"
    deadline = time.monotonic() + _MAX_POLL_SECONDS

    while not _CANCEL_EVENT.is_set():
        if time.monotonic() > deadline:
            raise AiGeneratorApiError(
                "Tripo 3D: Tiempo máximo de espera excedido durante la generación."
            )

        resp = _http_json_request(poll_url, "Tripo 3D", api_key, method="GET", timeout=30)
        task_data = resp.get("data") if isinstance(resp.get("data"), dict) else resp
        status = str(task_data.get("status", "")).lower()
        try:
            progress = int(task_data.get("progress", 0) or 0)
        except (ValueError, TypeError):
            progress = 0

        if status == "success":
            glb_url = _extract_tripo_glb_url(task_data)
            if not glb_url:
                raise AiGeneratorApiError("Tripo 3D: La tarea terminó sin URL de archivo GLB.")
            _update_job_state(status_text="Descargando modelo GLB...", progress=95)
            return _download_glb_file(glb_url, "TRIPO", asset_type)

        if status in ("failed", "cancelled", "canceled", "banned", "expired", "unknown"):
            reason = task_data.get("error_msg") or task_data.get("message") or status
            raise AiGeneratorApiError(f"Tripo 3D: La generación falló ({reason}).")

        _update_job_state(
            status_text=f"Generando malla ({progress}%)...",
            progress=max(5, min(90, progress)),
        )
        _CANCEL_EVENT.wait(_POLL_INTERVAL_SECONDS)

    return None


def _generation_worker(provider, api_key, mode, enhanced_prompt, image_source, asset_type):
    """Hilo secundario: ejecuta llamadas REST, polling y descarga sin tocar bpy."""
    try:
        if provider == "TRIPO":
            glb_path = _run_tripo_job(api_key, mode, enhanced_prompt, image_source, asset_type)
        else:
            glb_path = _run_meshy_job(api_key, mode, enhanced_prompt, image_source, asset_type)

        if _CANCEL_EVENT.is_set():
            _safe_remove_file(glb_path)
            return

        if not glb_path:
            raise AiGeneratorApiError("No se pudo obtener el archivo GLB generado.")

        _update_job_state(
            downloaded_glb_path=glb_path,
            status_text="Importando GLB...",
            progress=98,
            pending_import=True,
            completed=False,
        )
    except Exception as exc:
        if _CANCEL_EVENT.is_set():
            return
        _LOG.error("AI 3D Generator background job failed", exc)
        _update_job_state(
            running=False,
            pending_import=False,
            completed=True,
            progress=0,
            status_text="Error en la generación",
            error_message=str(exc),
        )


def _find_scene_basemesh(scene, preferred_obj=None):
    """Localiza un basemesh válido de MPFB 2 en la escena (priorizando el ya seleccionado)."""
    if preferred_obj is not None and ObjectService.object_is_basemesh(preferred_obj):
        return preferred_obj
    for obj in getattr(scene, "objects", ()):
        if ObjectService.object_is_basemesh(obj):
            return obj
    return None


def _import_and_prepare_glb(glb_path, provider, asset_type, scene=None):
    """Importa el GLB en el hilo principal, limpia vacíos y prepara la selección."""
    target_scene = scene if scene is not None else bpy.context.scene
    preselected_basemesh = None
    for obj in getattr(bpy.context, "selected_objects", ()):
        if ObjectService.object_is_basemesh(obj):
            preselected_basemesh = obj
            break

    before_objects = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=glb_path)
    imported_objects = [obj for obj in bpy.data.objects if obj not in before_objects]

    imported_meshes = [obj for obj in imported_objects if obj.type == 'MESH']
    imported_empties = [obj for obj in imported_objects if obj.type == 'EMPTY']

    if not imported_meshes:
        raise RuntimeError("El archivo GLB importado no contiene ninguna malla.")

    for mesh_obj in imported_meshes:
        if mesh_obj.parent is not None:
            world_mat = mesh_obj.matrix_world.copy()
            mesh_obj.parent = None
            mesh_obj.matrix_world = world_mat

    remaining_empties = list(imported_empties)
    changed = True
    while changed:
        changed = False
        for empty in list(remaining_empties):
            if len(empty.children) == 0:
                bpy.data.objects.remove(empty, do_unlink=True)
                remaining_empties.remove(empty)
                changed = True

    target_mesh = max(
        imported_meshes,
        key=lambda obj: len(obj.data.vertices) if obj.data is not None and hasattr(obj.data, "vertices") else 0,
    )

    if len(imported_meshes) > 1:
        ObjectService.deselect_and_deactivate_all()
        for mesh_obj in imported_meshes:
            mesh_obj.select_set(True)
        bpy.context.view_layer.objects.active = target_mesh
        with bpy.context.temp_override(
            active_object=target_mesh,
            object=target_mesh,
            selected_objects=imported_meshes,
            selected_editable_objects=imported_meshes,
        ):
            bpy.ops.object.join()

    suffix = "Character" if asset_type == "CHARACTER" else "Outfit"
    target_mesh.name = f"AI_{provider.capitalize()}_{suffix}"

    basemesh = _find_scene_basemesh(target_scene, preferred_obj=preselected_basemesh)
    ObjectService.deselect_and_deactivate_all()
    if basemesh is not None:
        basemesh.select_set(True)
    target_mesh.select_set(True)
    bpy.context.view_layer.objects.active = target_mesh
    return target_mesh


def _poll_job_state_timer():
    """Timer en el hilo principal de Blender que sincroniza la UI e importa el GLB."""
    with _STATE_LOCK:
        dirty = bool(_JOB_STATE["dirty"])
        running = bool(_JOB_STATE["running"])
        pending_import = bool(_JOB_STATE["pending_import"])
        completed = bool(_JOB_STATE["completed"])
        status_text = _JOB_STATE["status_text"]
        progress = _JOB_STATE["progress"]
        error_message = _JOB_STATE["error_message"]
        glb_path = _JOB_STATE["downloaded_glb_path"]
        provider = _JOB_STATE["provider"]
        asset_type = _JOB_STATE["asset_type"]
        scene_name = _JOB_STATE["scene_name"]
        _JOB_STATE["dirty"] = False
        if pending_import:
            _JOB_STATE["pending_import"] = False

    scenes = getattr(bpy.data, "scenes", None)
    scene = scenes.get(scene_name) if scenes is not None and scene_name else None
    if scene is None:
        scene = bpy.context.scene

    if pending_import:
        _sync_scene_properties(scene, "Importando GLB...", 98, True, "")
        _tag_view3d_redraw()
        try:
            _import_and_prepare_glb(glb_path, provider, asset_type, scene=scene)
            next_tool = "AI CC Wrap" if asset_type == "CHARACTER" else "AI Wearable Outfit"
            final_status = f"Importado y listo para {next_tool}"
            _sync_scene_properties(scene, final_status, 100, False, "")
            with _STATE_LOCK:
                _JOB_STATE["running"] = False
                _JOB_STATE["completed"] = True
                _JOB_STATE["status_text"] = final_status
                _JOB_STATE["progress"] = 100
                _JOB_STATE["error_message"] = ""
                _JOB_STATE["timer_registered"] = False
        except Exception as exc:
            _LOG.error("Failed to import generated GLB", exc)
            _sync_scene_properties(scene, "Error al importar GLB", 0, False, str(exc))
            with _STATE_LOCK:
                _JOB_STATE["running"] = False
                _JOB_STATE["completed"] = True
                _JOB_STATE["status_text"] = "Error al importar GLB"
                _JOB_STATE["progress"] = 0
                _JOB_STATE["error_message"] = str(exc)
                _JOB_STATE["timer_registered"] = False
        _tag_view3d_redraw()
        return None

    if dirty:
        _sync_scene_properties(scene, status_text, progress, running, error_message)
        _tag_view3d_redraw()

    if completed and not running:
        _sync_scene_properties(scene, status_text, progress, False, error_message)
        with _STATE_LOCK:
            _JOB_STATE["timer_registered"] = False
        _tag_view3d_redraw()
        return None

    return _TIMER_INTERVAL_SECONDS


def _resolve_image_input(raw_path):
    """Normaliza una ruta local de Blender o URL pública de imagen."""
    cleaned = str(raw_path or "").strip()
    if cleaned.startswith(("http://", "https://")):
        _resolve_image_mime_and_ext(cleaned)
        return cleaned

    resolved = bpy.path.abspath(cleaned) if hasattr(bpy, "path") and hasattr(bpy.path, "abspath") else cleaned
    if not resolved or not os.path.isfile(resolved):
        raise ValueError("La imagen de referencia seleccionada no existe en disco.")
    _resolve_image_mime_and_ext(resolved)
    return resolved


class MPFB_OT_Generate3DModelOperator(MpfbOperator):
    """Genera un modelo 3D en segundo plano con Meshy o Tripo y lo importa automáticamente."""

    bl_idname = "mpfb.generate_3d_model"
    bl_label = "Generar Modelo 3D"
    bl_description = (
        "Envía el prompt o imagen a Meshy AI / Tripo 3D en segundo plano sin bloquear "
        "la interfaz e importa el GLB listo para AI CC Wrap o AI Wearable Outfit"
    )
    bl_options = {'REGISTER'}

    def get_logger(self):
        return _LOG

    @classmethod
    def poll(cls, context):
        _LOG.enter()
        return (
            context is not None
            and getattr(context, "scene", None) is not None
            and not is_generation_running()
        )

    def hardened_execute(self, context):
        _LOG.enter()
        from ..ai_generator_properties import AI_GENERATOR_PROPERTIES

        scene = context.scene

        if is_generation_running():
            self.report({'WARNING'}, "Ya hay una generación 3D en curso.")
            return {'CANCELLED'}

        if not getattr(bpy.app, "online_access", True):
            msg = "El acceso en línea está deshabilitado en las preferencias de Blender."
            _sync_scene_properties(scene, "Sin acceso en línea", 0, False, msg)
            self.report({'ERROR'}, msg)
            return {'CANCELLED'}

        provider = str(AI_GENERATOR_PROPERTIES.get_value("provider", "MESHY", entity_reference=scene))
        mode = str(AI_GENERATOR_PROPERTIES.get_value("generation_mode", "TEXT_TO_3D", entity_reference=scene))
        asset_type = str(AI_GENERATOR_PROPERTIES.get_value("asset_type", "CHARACTER", entity_reference=scene))
        api_key = AI_GENERATOR_PROPERTIES.get_active_api_key(scene)

        if not api_key:
            env_var = "TRIPO_API_KEY" if provider == "TRIPO" else "MESHY_API_KEY"
            msg = f"Ingresa la API Key de {provider} (o define la variable de entorno {env_var})."
            _sync_scene_properties(scene, "Falta API Key", 0, False, msg)
            self.report({'ERROR'}, msg)
            return {'CANCELLED'}

        enhanced_prompt = ""
        image_source = ""

        if mode == "TEXT_TO_3D":
            raw_prompt = str(AI_GENERATOR_PROPERTIES.get_value("prompt", "", entity_reference=scene) or "").strip()
            if not raw_prompt:
                msg = "Escribe un prompt descriptivo antes de generar el modelo 3D."
                _sync_scene_properties(scene, "Prompt vacío", 0, False, msg)
                self.report({'ERROR'}, msg)
                return {'CANCELLED'}
            enhanced_prompt = build_enhanced_prompt(raw_prompt, asset_type)
        else:
            raw_image = AI_GENERATOR_PROPERTIES.get_value("image_path", "", entity_reference=scene)
            try:
                image_source = _resolve_image_input(raw_image)
            except (ValueError, AiGeneratorApiError) as exc:
                _sync_scene_properties(scene, "Imagen inválida", 0, False, str(exc))
                self.report({'ERROR'}, str(exc))
                return {'CANCELLED'}

        _CANCEL_EVENT.clear()
        scene_name = getattr(scene, "name", "")
        with _STATE_LOCK:
            _JOB_STATE.update({
                "running": True,
                "status_text": "Enviando solicitud...",
                "progress": 0,
                "error_message": "",
                "downloaded_glb_path": "",
                "asset_type": asset_type,
                "provider": provider,
                "scene_name": scene_name,
                "pending_import": False,
                "completed": False,
                "dirty": True,
                "timer_registered": True,
            })

        _sync_scene_properties(scene, "Enviando solicitud...", 0, True, "")

        worker = threading.Thread(
            target=_generation_worker,
            args=(provider, api_key, mode, enhanced_prompt, image_source, asset_type),
            daemon=True,
        )
        worker.start()

        timers = getattr(bpy.app, "timers", None)
        if timers is not None and not timers.is_registered(_poll_job_state_timer):
            timers.register(_poll_job_state_timer, first_interval=0.25)

        self.report({'INFO'}, f"Generación 3D iniciada en segundo plano con {provider}.")
        return {'FINISHED'}


class MPFB_OT_CancelAiGenerationOperator(MpfbOperator):
    """Cancela la tarea de generación 3D actualmente en curso."""

    bl_idname = "mpfb.cancel_ai_generation"
    bl_label = "Cancelar Generación"
    bl_description = "Detiene el polling y cancela la generación 3D en segundo plano"
    bl_options = {'REGISTER'}

    def get_logger(self):
        return _LOG

    @classmethod
    def poll(cls, context):
        _LOG.enter()
        return is_generation_running()

    def hardened_execute(self, context):
        _LOG.enter()
        scene = getattr(context, "scene", None) if context is not None else None
        cancel_active_generation(scene=scene)
        self.report({'INFO'}, "Generación 3D cancelada.")
        return {'FINISHED'}


ClassManager.add_class(MPFB_OT_Generate3DModelOperator)
ClassManager.add_class(MPFB_OT_CancelAiGenerationOperator)
