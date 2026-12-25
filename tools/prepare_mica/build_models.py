#!/usr/bin/env python3
"""Herramienta independiente para preparar mica.onnx (INT8 CPU) y flame_model.npz.

Ejecutar fuera de Blender en un entorno Python 3.10+ temporal con:
    pip install -r tools/prepare_mica/requirements.txt
    python tools/prepare_mica/build_models.py --flame-pkl <ruta_a_generic_model.pkl>
"""

import argparse
import contextlib
import html
import http.cookiejar
import inspect
import logging
import os
from pathlib import Path
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import types
import urllib.error
import urllib.parse
import urllib.request

MICA_REPO_URL = "https://github.com/Zielon/MICA.git"
MICA_GDRIVE_FILE_ID = "1bYsI_spptzyuFmfLYqYkcJA6GZWZViNt"
MICA_DOWNLOAD_URLS = (
    f"https://drive.usercontent.google.com/download?id={MICA_GDRIVE_FILE_ID}&export=download&confirm=t",
    f"https://drive.google.com/uc?export=download&id={MICA_GDRIVE_FILE_ID}",
)
MIN_MICA_TAR_BYTES = 1 * 1024 * 1024
DEFAULT_OUTPUT_DIR = (
    Path(__file__).resolve().parents[2] / "src" / "mpfb" / "ui" / "ai_headshot" / "models"
)
MICA_MODEL_FILENAME = "mica.onnx"
MICA_FP32_FILENAME = "mica_fp32.onnx"
FLAME_MODEL_FILENAME = "flame_model.npz"
EXPECTED_N_SHAPE = 300
EXPECTED_Z_DIM = 512
EXPECTED_MAP_HIDDEN_DIM = 300
EXPECTED_MAP_HIDDEN_LAYERS = 3


class _ChumpyStub:
    """Marcador seguro para deserializar objetos chumpy sin tener chumpy instalado."""

    def __new__(cls, *args, **kwargs):
        instance = super().__new__(cls)
        instance._args = args
        instance._kwargs = kwargs
        instance._state = None
        return instance

    def __init__(self, *args, **kwargs):
        # Conserva los argumentos capturados en __new__ sin ejecutar lógica de chumpy.
        pass

    def __setstate__(self, state):
        self._state = state

    def __call__(self, *args, **kwargs):
        return _ChumpyStub(*args, **kwargs)


class _IgnoredExternalStub:
    """Marcador seguro para dependencias externas no requeridas (ej. scipy.sparse)."""

    def __new__(cls, *args, **kwargs):
        instance = super().__new__(cls)
        instance._args = args
        instance._kwargs = kwargs
        instance._state = None
        return instance

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        self._state = state

    def __call__(self, *args, **kwargs):
        return _IgnoredExternalStub(*args, **kwargs)


class ChumpySafeUnpickler(pickle.Unpickler):
    """Unpickler compatible con Python 3.10+ para generic_model.pkl sin chumpy ni scipy."""

    def find_class(self, module, name):
        if module == "chumpy" or module.startswith("chumpy."):
            return _ChumpyStub
        if module == "scipy" or module.startswith("scipy."):
            return _IgnoredExternalStub
        return super().find_class(module, name)


def load_flame_pkl(pkl_path):
    """Carga un archivo FLAME 2020 generic_model.pkl usando codificación latin1."""
    with open(pkl_path, "rb") as handle:
        return ChumpySafeUnpickler(handle, encoding="latin1").load()


def _is_array_like_leaf(value):
    np_mod = sys.modules.get("numpy")
    if np_mod is not None and isinstance(value, np_mod.ndarray):
        return True
    return isinstance(value, (list, tuple)) and bool(value)


def unwrap_chumpy_array(obj, _seen=None):
    """Extrae recursivamente la matriz subyacente de un objeto _ChumpyStub o array."""
    if not isinstance(obj, _ChumpyStub):
        return obj

    if _seen is None:
        _seen = set()
    obj_id = id(obj)
    if obj_id in _seen:
        raise ValueError("Referencia circular detectada al desenvolver objeto chumpy.")
    _seen.add(obj_id)

    priority_keys = ("x", "_x", "r", "_r", "a", "_a", "data", "arr", "value")
    state = obj._state

    if isinstance(state, dict):
        for key in priority_keys:
            if key in state and state[key] is not None:
                candidate = state[key]
                if isinstance(candidate, _ChumpyStub):
                    return unwrap_chumpy_array(candidate, _seen)
                if not isinstance(candidate, _IgnoredExternalStub):
                    return candidate
        for value in state.values():
            if isinstance(value, _ChumpyStub):
                try:
                    return unwrap_chumpy_array(value, _seen)
                except ValueError:
                    continue
            if _is_array_like_leaf(value):
                return value
    elif isinstance(state, (tuple, list)):
        for item in state:
            if isinstance(item, dict):
                temp = _ChumpyStub()
                temp._state = item
                try:
                    return unwrap_chumpy_array(temp, _seen)
                except ValueError:
                    continue
            elif isinstance(item, _ChumpyStub):
                return unwrap_chumpy_array(item, _seen)
            elif _is_array_like_leaf(item):
                return item
    elif state is not None and not isinstance(state, _IgnoredExternalStub):
        return state

    for arg in obj._args:
        if isinstance(arg, _ChumpyStub):
            return unwrap_chumpy_array(arg, _seen)
        if _is_array_like_leaf(arg):
            return arg

    raise ValueError(
        f"No se pudo extraer la matriz numérica desde el objeto chumpy ({type(state).__name__})."
    )


def convert_flame_pkl_to_npz(pkl_path, output_npz_path, n_shape=EXPECTED_N_SHAPE):
    """Extrae v_template, shapedirs (primeros n_shape) y faces de generic_model.pkl."""
    import numpy as np

    pkl_path = Path(pkl_path)
    if not pkl_path.is_file():
        raise FileNotFoundError(f"No se encontró el archivo FLAME pkl: {pkl_path}")

    print(f"[FLAME] Cargando {pkl_path} sin chumpy...")
    raw = load_flame_pkl(pkl_path)

    def _get_field(name):
        if isinstance(raw, dict):
            return raw[name]
        if hasattr(raw, name):
            return getattr(raw, name)
        raise KeyError(name)

    def _has_field(name):
        if isinstance(raw, dict):
            return name in raw
        return hasattr(raw, name)

    v_template = np.ascontiguousarray(unwrap_chumpy_array(_get_field("v_template")), dtype=np.float32)
    if v_template.ndim != 2 or v_template.shape[1] != 3:
        raise ValueError(f"Forma inválida para v_template: {v_template.shape} (esperada: (N, 3)).")

    shapedirs_all = np.asarray(unwrap_chumpy_array(_get_field("shapedirs")), dtype=np.float32)
    if shapedirs_all.ndim != 3 or shapedirs_all.shape[0] != v_template.shape[0] or shapedirs_all.shape[1] != 3:
        raise ValueError(
            f"Forma inválida para shapedirs: {shapedirs_all.shape} "
            f"(esperada: ({v_template.shape[0]}, 3, K))."
        )
    if shapedirs_all.shape[2] < 1:
        raise ValueError(f"shapedirs no contiene componentes de forma: {shapedirs_all.shape}.")
    if shapedirs_all.shape[2] < n_shape:
        print(
            f"[FLAME] AVISO: shapedirs solo tiene {shapedirs_all.shape[2]} componentes "
            f"(menos de {n_shape})."
        )
    take_k = min(n_shape, shapedirs_all.shape[2])
    shapedirs = np.ascontiguousarray(shapedirs_all[:, :, :take_k], dtype=np.float32)

    if _has_field("f"):
        faces_raw = _get_field("f")
    elif _has_field("faces"):
        faces_raw = _get_field("faces")
    else:
        raise KeyError("generic_model.pkl no contiene la clave de caras 'f' ni 'faces'.")
    faces = np.ascontiguousarray(unwrap_chumpy_array(faces_raw), dtype=np.int32)
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.shape[0] <= 0:
        raise ValueError(f"Forma inválida para faces: {faces.shape} (esperada: (F, 3)).")

    output_npz_path = Path(output_npz_path)
    output_npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(output_npz_path),
        v_template=v_template,
        shapedirs=shapedirs,
        faces=faces,
    )
    size_mb = output_npz_path.stat().st_size / (1024 * 1024)
    print(
        f"[FLAME] Guardado {output_npz_path} ({size_mb:.2f} MB) | "
        f"v_template={v_template.shape}, shapedirs={shapedirs.shape}, faces={faces.shape}"
    )
    return {
        "path": str(output_npz_path),
        "size_mb": size_mb,
        "v_template_shape": v_template.shape,
        "shapedirs_shape": shapedirs.shape,
        "faces_shape": faces.shape,
    }


def _strip_prefix(key, prefix):
    return key[len(prefix):] if key.startswith(prefix) else key


def _strip_module_prefix(state_dict):
    cleaned = {}
    for key, value in state_dict.items():
        cleaned[_strip_prefix(key, "module.")] = value
    return cleaned


def extract_mica_state_dicts(checkpoint):
    """Extrae state_dicts de arcface y flameModel.regressor desde distintos formatos de mica.tar."""
    if not isinstance(checkpoint, dict):
        raise ValueError(
            f"Formato de checkpoint no soportado: {type(checkpoint).__name__} (esperado: dict)."
        )

    top_keys = sorted(str(k) for k in checkpoint.keys())
    print(f"[MICA] Claves principales en el checkpoint: {top_keys}")

    arcface_sd = {}
    regressor_sd = {}

    if "arcface" in checkpoint and isinstance(checkpoint["arcface"], dict):
        arcface_sd = _strip_module_prefix(checkpoint["arcface"])

    if "flameModel" in checkpoint and isinstance(checkpoint["flameModel"], dict):
        flame_sd = _strip_module_prefix(checkpoint["flameModel"])
        has_regressor_prefix = any(k.startswith("regressor.") for k in flame_sd)
        if has_regressor_prefix:
            regressor_sd = {
                _strip_prefix(k, "regressor."): v
                for k, v in flame_sd.items()
                if k.startswith("regressor.")
            }
        else:
            regressor_sd = {
                k: v
                for k, v in flame_sd.items()
                if k.startswith("network.") or k.startswith("output.")
            }
    elif "regressor" in checkpoint and isinstance(checkpoint["regressor"], dict):
        regressor_sd = _strip_module_prefix(checkpoint["regressor"])

    # Respaldo para checkpoints guardados como state_dict plano (o bajo state_dict / model).
    if not arcface_sd or not regressor_sd:
        flat_candidate = None
        for wrapper_key in ("state_dict", "model"):
            if wrapper_key in checkpoint and isinstance(checkpoint[wrapper_key], dict):
                flat_candidate = checkpoint[wrapper_key]
                break
        if flat_candidate is None:
            flat_candidate = checkpoint

        flat_sd = _strip_module_prefix(flat_candidate)
        if not arcface_sd:
            arcface_sd = {
                _strip_prefix(k, "arcface."): v
                for k, v in flat_sd.items()
                if k.startswith("arcface.")
            }
        if not regressor_sd:
            for reg_prefix in ("flameModel.regressor.", "flame_model.regressor.", "regressor."):
                extracted = {
                    _strip_prefix(k, reg_prefix): v
                    for k, v in flat_sd.items()
                    if k.startswith(reg_prefix)
                }
                if extracted:
                    regressor_sd = extracted
                    break

    if not arcface_sd or not regressor_sd:
        raise ValueError(
            "No se pudieron localizar los pesos de 'arcface' y 'flameModel.regressor' "
            f"en el checkpoint. Claves encontradas: {top_keys}"
        )

    print(
        f"[MICA] Pesos extraídos: arcface={len(arcface_sd)} tensores, "
        f"regressor={len(regressor_sd)} tensores."
    )
    return arcface_sd, regressor_sd


def infer_mapping_dimensions(
    regressor_sd,
    default_z_dim=EXPECTED_Z_DIM,
    default_hidden_dim=EXPECTED_MAP_HIDDEN_DIM,
    default_output_dim=EXPECTED_N_SHAPE,
    default_hidden=EXPECTED_MAP_HIDDEN_LAYERS,
):
    """Deduce o valida las dimensiones de MappingNetwork desde su state_dict."""
    z_dim = default_z_dim
    hidden_dim = default_hidden_dim
    output_dim = default_output_dim
    hidden_layers = default_hidden

    w0 = regressor_sd.get("network.0.weight")
    if w0 is not None and hasattr(w0, "shape") and len(w0.shape) == 2:
        hidden_dim, z_dim = int(w0.shape[0]), int(w0.shape[1])

    wo = regressor_sd.get("output.weight")
    if wo is not None and hasattr(wo, "shape") and len(wo.shape) == 2:
        output_dim = int(wo.shape[0])

    layer_indices = []
    for key in regressor_sd:
        match = re.match(r"^network\.(\d+)\.weight$", key)
        if match:
            layer_indices.append(int(match.group(1)))
    if layer_indices:
        # MappingNetwork.network tiene (1 + hidden) capas lineales indexadas 0..hidden.
        hidden_layers = max(layer_indices)

    return z_dim, hidden_dim, output_dim, hidden_layers


def ensure_mica_repo(mica_repo_arg, work_dir):
    """Usa un clon existente de Zielon/MICA o lo clona temporalmente con --depth 1."""
    if mica_repo_arg:
        repo_path = Path(mica_repo_arg).resolve()
        if not (repo_path / "models" / "arcface.py").is_file() or not (
            repo_path / "models" / "generator.py"
        ).is_file():
            raise FileNotFoundError(
                f"El directorio indicado en --mica-repo no parece ser un clon válido de MICA: {repo_path}"
            )
        print(f"[MICA] Usando repositorio existente: {repo_path}")
        return repo_path

    clone_dir = Path(work_dir) / "MICA"
    print(f"[MICA] Clonando {MICA_REPO_URL} en {clone_dir}...")
    try:
        proc = subprocess.run(
            ["git", "clone", "--depth", "1", MICA_REPO_URL, str(clone_dir)],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "No se encontró el comando 'git'. Instálalo o indica un clon local con --mica-repo."
        ) from exc

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"Error al clonar {MICA_REPO_URL}: {err}")

    return clone_dir


def _extract_gdrive_confirm_url(html_text, fallback_base_url):
    """Extrae la URL de confirmación de descarga desde una página intermedia de Google Drive."""
    form_match = re.search(
        r'<form[^>]+id=["\']download-form["\'][^>]+action=["\']([^"\']+)["\'][^>]*>(.*?)</form>',
        html_text,
        re.IGNORECASE | re.DOTALL,
    )
    if form_match:
        action = html.unescape(form_match.group(1))
        body = form_match.group(2)
        params = {}
        for input_match in re.finditer(r"<input[^>]+>", body, re.IGNORECASE):
            tag = input_match.group(0)
            name_m = re.search(r'name=["\']([^"\']+)["\']', tag, re.IGNORECASE)
            val_m = re.search(r'value=["\']([^"\']*)["\']', tag, re.IGNORECASE)
            if name_m:
                params[name_m.group(1)] = html.unescape(val_m.group(1)) if val_m else ""
        if params:
            sep = "&" if "?" in action else "?"
            return action + sep + urllib.parse.urlencode(params)

    confirm_match = re.search(r'confirm=([0-9A-Za-z_-]+)', html_text)
    if confirm_match:
        token = confirm_match.group(1)
        parsed = urllib.parse.urlparse(fallback_base_url)
        query = urllib.parse.parse_qs(parsed.query)
        query["confirm"] = [token]
        return urllib.parse.urlunparse(parsed._replace(query=urllib.parse.urlencode(query, doseq=True)))
    return None


def _is_html_file(path):
    try:
        with open(path, "rb") as handle:
            head = handle.read(512).lstrip().lower()
        return head.startswith(b"<!doctype html") or head.startswith(b"<html")
    except OSError:
        return False


def _render_progress(downloaded, total_bytes):
    downloaded_mb = downloaded / (1024 * 1024)
    if total_bytes and total_bytes > 0:
        pct = min(100.0, (downloaded / total_bytes) * 100.0)
        total_mb = total_bytes / (1024 * 1024)
        bar_width = 28
        filled = int(bar_width * pct / 100.0)
        bar = "█" * filled + "░" * (bar_width - filled)
        sys.stdout.write(f"\r[MICA] [{bar}] {pct:5.1f}% ({downloaded_mb:.1f} / {total_mb:.1f} MB)")
    else:
        sys.stdout.write(f"\r[MICA] Descargado: {downloaded_mb:.1f} MB")
    sys.stdout.flush()


def _download_with_opener(opener, url, part_path, allow_gdrive_confirm=True):
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (compatible; MPFB2-MICA-Prep/1.0)"},
    )
    with opener.open(req, timeout=120) as resp:
        content_type = (resp.headers.get("Content-Type") or "").lower()
        total_header = resp.headers.get("Content-Length")
        total_bytes = int(total_header) if total_header and total_header.isdigit() else 0

        if "text/html" in content_type and allow_gdrive_confirm:
            raw_html = resp.read().decode("utf-8", errors="replace")
            confirm_url = _extract_gdrive_confirm_url(raw_html, url)
            if confirm_url:
                return _download_with_opener(
                    opener, confirm_url, part_path, allow_gdrive_confirm=False
                )
            raise RuntimeError(
                "Google Drive devolvió una página HTML en lugar de mica.tar "
                "(posible límite de cuota temporal)."
            )

        downloaded = 0
        chunk_size = 256 * 1024
        with open(part_path, "wb") as out:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                _render_progress(downloaded, total_bytes)
        sys.stdout.write("\n")
        sys.stdout.flush()


def download_mica_weights(dest_path, url_override=None):
    """Descarga mica.tar con barra de progreso, soporte de cookies Google Drive y validación."""
    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")

    urls = (url_override,) if url_override else MICA_DOWNLOAD_URLS
    cookie_jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cookie_jar))
    errors = []

    for url in urls:
        print(f"[MICA] Descargando pesos desde {url}...")
        try:
            if part_path.exists():
                part_path.unlink()
            _download_with_opener(opener, url, part_path, allow_gdrive_confirm=True)

            if _is_html_file(part_path):
                raise RuntimeError(
                    "El archivo descargado es HTML (posible límite de cuota o aviso de Google Drive)."
                )
            size_bytes = part_path.stat().st_size if part_path.exists() else 0
            if size_bytes < MIN_MICA_TAR_BYTES:
                raise RuntimeError(
                    f"Archivo descargado demasiado pequeño ({size_bytes} bytes)."
                )

            part_path.replace(dest_path)
            print(f"[MICA] Pesos guardados en {dest_path} ({size_bytes / (1024 * 1024):.1f} MB)")
            return dest_path
        except (urllib.error.URLError, urllib.error.HTTPError, OSError, RuntimeError) as exc:
            errors.append(f"{url} -> {exc}")
            if part_path.exists():
                with contextlib.suppress(OSError):
                    part_path.unlink()

    details = "\n  - ".join(errors)
    raise RuntimeError(
        "No se pudo descargar mica.tar automáticamente:\n"
        f"  - {details}\n"
        f"Descarga mica.tar manualmente desde Google Drive (ID {MICA_GDRIVE_FILE_ID}) "
        "y vuelve a ejecutar con: --mica-tar <ruta_a_mica.tar>"
    )


@contextlib.contextmanager
def _import_mica_architecture(mica_repo):
    """Importa Arcface, MappingNetwork y config de Zielon/MICA sin requerir loguru ni FLAME."""
    repo_str = str(Path(mica_repo).resolve())
    added_path = False
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
        added_path = True

    injected_modules = {}
    saved_modules = {}

    def _inject(name, module_obj):
        if name in sys.modules:
            saved_modules[name] = sys.modules[name]
        else:
            injected_modules[name] = True
        sys.modules[name] = module_obj

    try:
        if "loguru" not in sys.modules:
            try:
                import loguru  # noqa: F401
            except ImportError:
                loguru_stub = types.ModuleType("loguru")
                loguru_stub.logger = logging.getLogger("mica_prep")
                _inject("loguru", loguru_stub)

        # Evita cargar models/flame.py (que requiere chumpy/loguru y generic_model.pkl).
        flame_stub = types.ModuleType("models.flame")

        class _FlamePlaceholder:
            pass

        flame_stub.FLAME = _FlamePlaceholder
        _inject("models.flame", flame_stub)

        from models.arcface import Arcface
        from models.generator import MappingNetwork

        n_shape = EXPECTED_N_SHAPE
        mapping_layers = EXPECTED_MAP_HIDDEN_LAYERS
        try:
            from configs.config import get_cfg_defaults

            cfg = get_cfg_defaults()
            n_shape = int(getattr(cfg.model, "n_shape", EXPECTED_N_SHAPE))
            mapping_layers = int(getattr(cfg.model, "mapping_layers", EXPECTED_MAP_HIDDEN_LAYERS))
        except Exception as exc:
            print(f"[MICA] AVISO: usando hiperparámetros por defecto ({exc}).")

        yield Arcface, MappingNetwork, n_shape, mapping_layers
    finally:
        for name in list(injected_modules.keys()):
            sys.modules.pop(name, None)
        for name, mod in saved_modules.items():
            sys.modules[name] = mod
        if added_path:
            with contextlib.suppress(ValueError):
                sys.path.remove(repo_str)


def _load_torch_checkpoint(mica_tar_path):
    import torch

    try:
        return torch.load(str(mica_tar_path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(mica_tar_path), map_location="cpu")


def export_mica_to_onnx(mica_repo, mica_tar_path, fp32_onnx_path):
    """Exporta arcface + F.normalize + flameModel.regressor a mica_fp32.onnx (opset 14)."""
    import onnx
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    print(f"[MICA] Cargando checkpoint {mica_tar_path} en CPU...")
    checkpoint = _load_torch_checkpoint(mica_tar_path)
    arcface_sd, regressor_sd = extract_mica_state_dicts(checkpoint)

    with _import_mica_architecture(mica_repo) as (
        Arcface,
        MappingNetwork,
        cfg_n_shape,
        cfg_mapping_layers,
    ):
        z_dim, hidden_dim, output_dim, hidden_layers = infer_mapping_dimensions(
            regressor_sd,
            default_z_dim=EXPECTED_Z_DIM,
            default_hidden_dim=EXPECTED_MAP_HIDDEN_DIM,
            default_output_dim=cfg_n_shape,
            default_hidden=cfg_mapping_layers,
        )
        print(
            f"[MICA] Construyendo MappingNetwork(z_dim={z_dim}, hidden_dim={hidden_dim}, "
            f"output_dim={output_dim}, hidden={hidden_layers})"
        )
        arcface = Arcface(pretrained_path=None, fp16=False)
        regressor = MappingNetwork(z_dim, hidden_dim, output_dim, hidden=hidden_layers)

    class MicaExportWrapper(nn.Module):
        """Envoltorio FP32 CPU sin autocast CUDA que replica MICA.encode + regressor."""

        def __init__(self, arcface_module, regressor_module):
            super().__init__()
            self.arcface = arcface_module
            self.regressor = regressor_module

        def forward(self, images):
            x = self.arcface.conv1(images)
            x = self.arcface.bn1(x)
            x = self.arcface.prelu(x)
            x = self.arcface.layer1(x)
            x = self.arcface.layer2(x)
            x = self.arcface.layer3(x)
            x = self.arcface.layer4(x)
            x = self.arcface.bn2(x)
            x = torch.flatten(x, 1)
            x = self.arcface.dropout(x)
            x = self.arcface.fc(x)
            x = self.arcface.features(x)
            emb = F.normalize(x, p=2.0, dim=1)
            return self.regressor(emb)

    model = MicaExportWrapper(arcface, regressor)
    model.arcface.load_state_dict(arcface_sd, strict=True)
    model.regressor.load_state_dict(regressor_sd, strict=True)
    model.eval()

    dummy_input = torch.zeros((1, 3, 112, 112), dtype=torch.float32)
    with torch.no_grad():
        test_output = model(dummy_input)
    if tuple(test_output.shape) != (1, 300):
        raise ValueError(
            f"Salida inesperada de MICA en FP32: {tuple(test_output.shape)} (esperada: (1, 300))."
        )

    fp32_onnx_path = Path(fp32_onnx_path)
    fp32_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = {
        "opset_version": 14,
        "input_names": ["images"],
        "output_names": ["shape_code"],
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    print(f"[MICA] Exportando ONNX FP32 (opset 14) a {fp32_onnx_path}...")
    torch.onnx.export(model, dummy_input, str(fp32_onnx_path), **export_kwargs)

    onnx_model = onnx.load(str(fp32_onnx_path))
    onnx.checker.check_model(onnx_model)
    size_mb = fp32_onnx_path.stat().st_size / (1024 * 1024)
    print(f"[MICA] Exportación FP32 validada ({size_mb:.1f} MB).")
    return fp32_onnx_path


def quantize_mica_onnx(fp32_onnx_path, quantized_onnx_path):
    """Cuantiza mica_fp32.onnx a QUInt8 dinámico, valida inferencia CPU y borra el FP32."""
    import numpy as np
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    fp32_onnx_path = Path(fp32_onnx_path)
    quantized_onnx_path = Path(quantized_onnx_path)
    quantized_onnx_path.parent.mkdir(parents=True, exist_ok=True)

    fp32_mb = fp32_onnx_path.stat().st_size / (1024 * 1024)
    print(f"[MICA] Cuantizando {fp32_onnx_path} a INT8 (QUInt8) -> {quantized_onnx_path}...")
    quantize_dynamic(
        model_input=str(fp32_onnx_path),
        model_output=str(quantized_onnx_path),
        weight_type=QuantType.QUInt8,
    )

    session = ort.InferenceSession(str(quantized_onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    dummy = np.zeros((1, 3, 112, 112), dtype=np.float32)
    outputs = session.run(None, {input_name: dummy})
    out_arr = np.asarray(outputs[0], dtype=np.float32)
    if out_arr.shape != (1, 300):
        raise ValueError(
            f"Forma de salida inválida en mica.onnx cuantizado: {out_arr.shape} (esperada: (1, 300))."
        )
    if not np.all(np.isfinite(out_arr)):
        raise ValueError("mica.onnx cuantizado produjo valores no finitos (NaN/Inf).")

    del session
    quant_mb = quantized_onnx_path.stat().st_size / (1024 * 1024)
    print(
        f"[MICA] Cuantización validada en CPU: {fp32_mb:.1f} MB -> {quant_mb:.1f} MB "
        f"| salida={out_arr.shape}"
    )

    if fp32_onnx_path.exists():
        fp32_onnx_path.unlink()
        print(f"[MICA] Archivo temporal eliminado: {fp32_onnx_path}")

    return {"path": str(quantized_onnx_path), "size_mb": quant_mb, "output_shape": out_arr.shape}


def _copy_to_output(src_path, output_dir):
    src = Path(src_path).resolve()
    dst = Path(output_dir).resolve() / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src != dst:
        shutil.copy2(str(src), str(dst))
    return dst


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Prepara mica.onnx (cuantizado QUInt8 para CPU) y flame_model.npz "
            "para el módulo AI Headshot CPU de MPFB 2."
        )
    )
    parser.add_argument(
        "--flame-pkl",
        type=str,
        default=None,
        help="Ruta a generic_model.pkl de FLAME 2020 (opcional, pero necesario para generar flame_model.npz).",
    )
    parser.add_argument(
        "--mica-repo",
        type=str,
        default=None,
        help="Ruta a un clon local existente de https://github.com/Zielon/MICA.",
    )
    parser.add_argument(
        "--mica-tar",
        type=str,
        default=None,
        help="Ruta a un archivo mica.tar ya descargado localmente.",
    )
    parser.add_argument(
        "--mica-url",
        type=str,
        default=None,
        help="URL personalizada para descargar mica.tar (sobrescribe el enlace oficial de Google Drive).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Carpeta destino de los modelos (por defecto: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--skip-mica",
        action="store_true",
        help="Omite la descarga, exportación y cuantización de mica.onnx.",
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Conserva la carpeta temporal de clonado/descargas para depuración.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.skip_mica and not args.flame_pkl:
        print("[ERROR] Nada que hacer: se pasó --skip-mica sin proporcionar --flame-pkl.", file=sys.stderr)
        return 1

    work_dir = Path(tempfile.mkdtemp(prefix="mpfb_prepare_mica_"))
    generated = []
    try:
        if not args.skip_mica:
            mica_repo = ensure_mica_repo(args.mica_repo, work_dir)
            if args.mica_tar:
                mica_tar_path = Path(args.mica_tar).resolve()
                if not mica_tar_path.is_file():
                    raise FileNotFoundError(f"No se encontró el archivo indicado en --mica-tar: {mica_tar_path}")
                print(f"[MICA] Usando checkpoint local: {mica_tar_path}")
            else:
                existing_tar = mica_repo / "data" / "pretrained" / "mica.tar"
                if existing_tar.is_file() and not _is_html_file(existing_tar) and existing_tar.stat().st_size >= MIN_MICA_TAR_BYTES:
                    mica_tar_path = existing_tar
                    print(f"[MICA] Reutilizando checkpoint existente: {mica_tar_path}")
                else:
                    mica_tar_path = download_mica_weights(work_dir / "mica.tar", url_override=args.mica_url)

            fp32_onnx_path = work_dir / MICA_FP32_FILENAME
            quant_onnx_path = work_dir / MICA_MODEL_FILENAME
            export_mica_to_onnx(mica_repo, mica_tar_path, fp32_onnx_path)
            mica_info = quantize_mica_onnx(fp32_onnx_path, quant_onnx_path)
            dst_mica = _copy_to_output(quant_onnx_path, output_dir)
            generated.append((dst_mica, f"{mica_info['size_mb']:.1f} MB, salida {mica_info['output_shape']}"))

        if args.flame_pkl:
            temp_flame_npz = work_dir / FLAME_MODEL_FILENAME
            flame_info = convert_flame_pkl_to_npz(args.flame_pkl, temp_flame_npz)
            dst_flame = _copy_to_output(temp_flame_npz, output_dir)
            generated.append(
                (
                    dst_flame,
                    f"{flame_info['size_mb']:.2f} MB, v_template {flame_info['v_template_shape']}, "
                    f"shapedirs {flame_info['shapedirs_shape']}, faces {flame_info['faces_shape']}",
                )
            )
    except Exception as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1
    finally:
        if args.keep_temp:
            print(f"[INFO] Carpeta temporal conservada en: {work_dir}")
        else:
            shutil.rmtree(work_dir, ignore_errors=True)

    print("\n=== Resumen de preparación MICA/FLAME ===")
    for dst_path, details in generated:
        print(f"  OK  {dst_path} ({details})")
    if not args.flame_pkl:
        print(
            "\nNota: No se proporcionó --flame-pkl.\n"
            "Para generar flame_model.npz, regístrate en https://flame.is.tue.mpg.de/, "
            "descarga FLAME 2020 (generic_model.pkl) y ejecuta:\n"
            "  python tools/prepare_mica/build_models.py --skip-mica --flame-pkl <ruta_a_generic_model.pkl>"
        )
    print("\nSiguiente paso: abre Blender -> panel 'AI Headshot CPU' -> pulsa 'Verificar Modelos'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
