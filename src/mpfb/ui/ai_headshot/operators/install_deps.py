"""Operadores para instalar dependencias CPU (ONNX Runtime, OpenCV, MediaPipe) y abrir models/."""

import importlib
import importlib.util
import os
import subprocess
import sys
import threading
import time

import bpy

from .... import ClassManager
from ....services import LogService
from ...mpfboperator import MpfbOperator
from ..ai_headshot_properties import AI_HEADSHOT_PROPERTIES, MODELS_DIR

_LOG = LogService.get_logger("ai_headshot.operators.install_deps")

REQUIRED_PACKAGES = ("onnxruntime", "opencv-python-headless", "mediapipe")
_PACKAGE_CHECKS = (
    ("onnxruntime", "onnxruntime"),
    ("cv2", "opencv-python-headless"),
    ("mediapipe", "mediapipe"),
)
_DEPS_CACHE_TTL = 2.0
_TIMER_INTERVAL = 0.4

_DEPS_CACHE = {"timestamp": 0.0, "status": None}
_INSTALL_LOCK = threading.Lock()
_INSTALL_STATE = {
    "running": False,
    "status_text": "",
    "error_message": "",
    "completed": False,
    "dirty": False,
    "scene_name": "",
}


def get_deps_status(force_refresh=False):
    """Comprueba qué dependencias CPU están instaladas usando find_spec con caché breve."""
    now = time.monotonic()
    cached = _DEPS_CACHE["status"]
    if not force_refresh and cached is not None and (now - _DEPS_CACHE["timestamp"]) < _DEPS_CACHE_TTL:
        return dict(cached)

    status = {}
    missing = []
    for mod_name, pkg_name in _PACKAGE_CHECKS:
        try:
            found = importlib.util.find_spec(mod_name) is not None
        except (ImportError, ValueError):
            found = mod_name in sys.modules
        status[mod_name] = found
        if not found:
            missing.append(pkg_name)

    status["missing"] = missing
    status["all_installed"] = len(missing) == 0

    _DEPS_CACHE["timestamp"] = now
    _DEPS_CACHE["status"] = dict(status)
    return status


def is_installing_deps():
    """Indica de forma segura entre hilos si pip está instalando dependencias."""
    with _INSTALL_LOCK:
        return bool(_INSTALL_STATE["running"])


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


def cancel_active_install(scene=None):
    """Limpia el estado y desregistra el timer de instalación al desactivar el add-on."""
    with _INSTALL_LOCK:
        _INSTALL_STATE["running"] = False
        _INSTALL_STATE["completed"] = True
        _INSTALL_STATE["dirty"] = False
        _INSTALL_STATE["status_text"] = ""
        _INSTALL_STATE["error_message"] = ""

    timers = getattr(bpy.app, "timers", None)
    if timers is not None:
        try:
            if timers.is_registered(_poll_install_timer):
                timers.unregister(_poll_install_timer)
        except Exception as exc:
            _LOG.debug("Could not unregister install timer", exc)

    if scene is not None:
        AI_HEADSHOT_PROPERTIES.set_value("status", "Listo", entity_reference=scene)
        _tag_view3d_redraw()


def _install_worker():
    """Instala onnxruntime (CPU), opencv-python-headless y mediapipe en el Python de Blender."""
    cmd = [sys.executable, "-m", "pip", "install", "--upgrade", *REQUIRED_PACKAGES]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        importlib.invalidate_caches()
        get_deps_status(force_refresh=True)

        if proc.returncode == 0:
            with _INSTALL_LOCK:
                _INSTALL_STATE.update({
                    "running": False,
                    "completed": True,
                    "dirty": True,
                    "status_text": "Dependencias CPU instaladas correctamente",
                    "error_message": "",
                })
        else:
            err_tail = (proc.stderr or proc.stdout or "").strip()[-300:]
            with _INSTALL_LOCK:
                _INSTALL_STATE.update({
                    "running": False,
                    "completed": True,
                    "dirty": True,
                    "status_text": "Error al instalar dependencias CPU",
                    "error_message": err_tail or f"pip devolvió código {proc.returncode}",
                })
    except Exception as exc:
        _LOG.error("Dependency installation failed", exc)
        with _INSTALL_LOCK:
            _INSTALL_STATE.update({
                "running": False,
                "completed": True,
                "dirty": True,
                "status_text": "Error al instalar dependencias CPU",
                "error_message": str(exc),
            })


def _poll_install_timer():
    """Sincroniza el progreso de instalación en el hilo principal de Blender."""
    with _INSTALL_LOCK:
        dirty = bool(_INSTALL_STATE["dirty"])
        running = bool(_INSTALL_STATE["running"])
        completed = bool(_INSTALL_STATE["completed"])
        status_text = _INSTALL_STATE["status_text"]
        error_message = _INSTALL_STATE["error_message"]
        scene_name = _INSTALL_STATE["scene_name"]
        _INSTALL_STATE["dirty"] = False

    scenes = getattr(bpy.data, "scenes", None)
    scene = scenes.get(scene_name) if scenes is not None and scene_name else None
    if scene is None:
        scene = bpy.context.scene

    if dirty and scene is not None:
        AI_HEADSHOT_PROPERTIES.set_value("status", status_text, entity_reference=scene)
        AI_HEADSHOT_PROPERTIES.set_value("last_error", error_message, entity_reference=scene)
        _tag_view3d_redraw()

    if completed and not running:
        return None
    return _TIMER_INTERVAL


class MPFB_OT_InstallHeadshotDepsOperator(MpfbOperator):
    """Instala onnxruntime (CPU), opencv-python-headless y mediapipe en el Python de Blender."""

    bl_idname = "mpfb.install_headshot_deps"
    bl_label = "Instalar Dependencias CPU"
    bl_description = (
        "Instala onnxruntime (versión CPU estándar), opencv-python-headless y mediapipe "
        "sin instalar PyTorch ni CUDA"
    )
    bl_options = {'REGISTER'}

    def get_logger(self):
        return _LOG

    @classmethod
    def poll(cls, context):
        _LOG.enter()
        return not is_installing_deps()

    def hardened_execute(self, context):
        _LOG.enter()
        scene = context.scene

        if is_installing_deps():
            self.report({'WARNING'}, "Ya hay una instalación de dependencias en curso.")
            return {'CANCELLED'}

        if not getattr(bpy.app, "online_access", True):
            msg = "El acceso en línea está deshabilitado en las preferencias de Blender."
            AI_HEADSHOT_PROPERTIES.set_value("last_error", msg, entity_reference=scene)
            self.report({'ERROR'}, msg)
            return {'CANCELLED'}

        with _INSTALL_LOCK:
            _INSTALL_STATE.update({
                "running": True,
                "completed": False,
                "dirty": True,
                "status_text": "Instalando dependencias CPU (onnxruntime, OpenCV, MediaPipe)...",
                "error_message": "",
                "scene_name": getattr(scene, "name", ""),
            })

        AI_HEADSHOT_PROPERTIES.set_value(
            "status",
            "Instalando dependencias CPU (onnxruntime, OpenCV, MediaPipe)...",
            entity_reference=scene,
        )
        AI_HEADSHOT_PROPERTIES.set_value("last_error", "", entity_reference=scene)

        worker = threading.Thread(target=_install_worker, daemon=True)
        worker.start()

        timers = getattr(bpy.app, "timers", None)
        if timers is not None and not timers.is_registered(_poll_install_timer):
            timers.register(_poll_install_timer, first_interval=0.25)

        self.report({'INFO'}, "Instalación de dependencias CPU iniciada en segundo plano.")
        return {'FINISHED'}


class MPFB_OT_OpenHeadshotModelsFolderOperator(MpfbOperator):
    """Abre en el explorador del sistema la carpeta models/ donde van mica.onnx y flame_model.npz."""

    bl_idname = "mpfb.open_headshot_models_folder"
    bl_label = "Abrir carpeta de modelos"
    bl_description = "Abre la carpeta local src/mpfb/ui/ai_headshot/models/ en el explorador de archivos"
    bl_options = {'REGISTER'}

    def get_logger(self):
        return _LOG

    def hardened_execute(self, context):
        _LOG.enter()
        os.makedirs(MODELS_DIR, exist_ok=True)
        try:
            bpy.ops.wm.path_open(filepath=MODELS_DIR)
        except Exception as exc:
            _LOG.error("Could not open models folder", exc)
            self.report({'ERROR'}, f"No se pudo abrir la carpeta de modelos: {exc}")
            return {'CANCELLED'}
        return {'FINISHED'}


ClassManager.add_class(MPFB_OT_InstallHeadshotDepsOperator)
ClassManager.add_class(MPFB_OT_OpenHeadshotModelsFolderOperator)
