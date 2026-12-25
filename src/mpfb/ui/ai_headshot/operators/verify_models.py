"""Operador para verificar la integridad y dimensiones de mica.onnx y flame_model.npz."""

import gc
import os

from .... import ClassManager
from ....services import LogService
from ...mpfboperator import MpfbOperator
from ..ai_headshot_properties import (
    AI_HEADSHOT_PROPERTIES,
    FLAME_MODEL_FILENAME,
    MICA_MODEL_FILENAME,
    MODELS_DIR,
)

_LOG = LogService.get_logger("ai_headshot.operators.verify_models")

PREPARE_MODELS_CMD = "python tools/prepare_mica/build_models.py --flame-pkl <ruta_a_generic_model.pkl>"
EXPECTED_MICA_INPUT_CHW = (3, 112, 112)
EXPECTED_MICA_OUTPUT_DIM = 300
EXPECTED_FLAME_VERTICES = 5023
EXPECTED_FLAME_MIN_SHAPEDIRS = 300


def _is_valid_batch_dim(dim):
    """Acepta batch fijo igual a 1 o dinámico (None/str) en metadatos ONNX."""
    return dim is None or isinstance(dim, str) or dim == 1


def verify_headshot_models(models_dir=None):
    """Valida presencia y dimensiones de entrada/salida de mica.onnx y flame_model.npz."""
    target_dir = models_dir if models_dir is not None else MODELS_DIR
    mica_path = os.path.join(target_dir, MICA_MODEL_FILENAME)
    flame_path = os.path.join(target_dir, FLAME_MODEL_FILENAME)

    missing = []
    errors = []
    details = {}
    mica_ok = False
    flame_ok = False

    if not os.path.isfile(mica_path):
        missing.append(MICA_MODEL_FILENAME)
    else:
        session = None
        try:
            import onnxruntime as ort  # Lazy import

            session = ort.InferenceSession(mica_path, providers=["CPUExecutionProvider"])
            inputs = session.get_inputs()
            outputs = session.get_outputs()
            if not inputs or not outputs:
                errors.append(f"{MICA_MODEL_FILENAME} no expone tensores de entrada/salida válidos")
            else:
                in_tensor = inputs[0]
                out_tensor = outputs[0]
                in_shape = tuple(in_tensor.shape)
                out_shape = tuple(out_tensor.shape)

                in_ok = (
                    len(in_shape) == 4
                    and _is_valid_batch_dim(in_shape[0])
                    and tuple(in_shape[1:]) == EXPECTED_MICA_INPUT_CHW
                )
                out_ok = (
                    (len(out_shape) == 2 and _is_valid_batch_dim(out_shape[0]) and out_shape[1] == EXPECTED_MICA_OUTPUT_DIM)
                    or (len(out_shape) == 1 and out_shape[0] == EXPECTED_MICA_OUTPUT_DIM)
                )

                size_mb = os.path.getsize(mica_path) / (1024 * 1024)
                details["mica"] = {
                    "input_name": getattr(in_tensor, "name", ""),
                    "input_shape": in_shape,
                    "output_name": getattr(out_tensor, "name", ""),
                    "output_shape": out_shape,
                    "size_mb": size_mb,
                }

                if not in_ok:
                    errors.append(
                        f"{MICA_MODEL_FILENAME}: entrada inválida {in_shape} "
                        f"(esperada: (1, {EXPECTED_MICA_INPUT_CHW[0]}, {EXPECTED_MICA_INPUT_CHW[1]}, {EXPECTED_MICA_INPUT_CHW[2]}))"
                    )
                if not out_ok:
                    errors.append(
                        f"{MICA_MODEL_FILENAME}: salida inválida {out_shape} "
                        f"(esperada: (1, {EXPECTED_MICA_OUTPUT_DIM}))"
                    )
                mica_ok = in_ok and out_ok
        except ImportError:
            errors.append(
                "onnxruntime no está instalado en Blender. Pulsa 'Instalar Dependencias CPU' primero."
            )
        except Exception as exc:
            _LOG.error("Failed to validate mica.onnx", exc)
            errors.append(f"{MICA_MODEL_FILENAME} inválido: {exc}")
        finally:
            if session is not None:
                del session

    if not os.path.isfile(flame_path):
        missing.append(FLAME_MODEL_FILENAME)
    else:
        try:
            import numpy as np  # Lazy import

            with np.load(flame_path) as data:
                has_v_template = "v_template" in data
                has_shapedirs = "shapedirs" in data
                faces_key = "faces" if "faces" in data else ("f" if "f" in data else None)

                flame_errors = []
                v_shape = None
                sd_shape = None
                f_shape = None

                if not has_v_template:
                    flame_errors.append(f"{FLAME_MODEL_FILENAME}: falta 'v_template'")
                else:
                    v_shape = tuple(data["v_template"].shape)
                    if v_shape != (EXPECTED_FLAME_VERTICES, 3):
                        flame_errors.append(
                            f"{FLAME_MODEL_FILENAME}: v_template inválido {v_shape} "
                            f"(esperada: ({EXPECTED_FLAME_VERTICES}, 3))"
                        )

                if not has_shapedirs:
                    flame_errors.append(f"{FLAME_MODEL_FILENAME}: falta 'shapedirs'")
                else:
                    sd_shape = tuple(data["shapedirs"].shape)
                    if (
                        len(sd_shape) != 3
                        or sd_shape[0] != EXPECTED_FLAME_VERTICES
                        or sd_shape[1] != 3
                        or sd_shape[2] < EXPECTED_FLAME_MIN_SHAPEDIRS
                    ):
                        flame_errors.append(
                            f"{FLAME_MODEL_FILENAME}: shapedirs inválido {sd_shape} "
                            f"(esperada: ({EXPECTED_FLAME_VERTICES}, 3, >={EXPECTED_FLAME_MIN_SHAPEDIRS}))"
                        )

                if faces_key is None:
                    flame_errors.append(f"{FLAME_MODEL_FILENAME}: falta 'faces' o 'f'")
                else:
                    f_shape = tuple(data[faces_key].shape)
                    if len(f_shape) != 2 or f_shape[1] != 3 or f_shape[0] <= 0:
                        flame_errors.append(
                            f"{FLAME_MODEL_FILENAME}: {faces_key} inválido {f_shape} (esperada: (F, 3))"
                        )

                size_mb = os.path.getsize(flame_path) / (1024 * 1024)
                details["flame"] = {
                    "v_template_shape": v_shape,
                    "shapedirs_shape": sd_shape,
                    "faces_shape": f_shape,
                    "size_mb": size_mb,
                }

                if flame_errors:
                    errors.extend(flame_errors)
                else:
                    flame_ok = True
        except ImportError:
            errors.append("numpy no está disponible en el entorno de Python de Blender.")
        except Exception as exc:
            _LOG.error("Failed to validate flame_model.npz", exc)
            errors.append(f"{FLAME_MODEL_FILENAME} inválido: {exc}")

    gc.collect()
    return {
        "ok": (not missing) and (not errors) and mica_ok and flame_ok,
        "missing": missing,
        "mica_ok": mica_ok,
        "flame_ok": flame_ok,
        "errors": errors,
        "details": details,
        "command_hint": PREPARE_MODELS_CMD,
    }


class MPFB_OT_VerifyHeadshotModelsOperator(MpfbOperator):
    """Verifica la integridad y dimensiones de mica.onnx y flame_model.npz en models/."""

    bl_idname = "mpfb.verify_headshot_models"
    bl_label = "Verificar Modelos MICA/FLAME"
    bl_description = (
        "Verifica la integridad y dimensiones de entrada/salida de mica.onnx y flame_model.npz"
    )
    bl_options = {'REGISTER'}

    def get_logger(self):
        return _LOG

    def hardened_execute(self, context):
        _LOG.enter()
        scene = getattr(context, "scene", None)
        result = verify_headshot_models()

        if result["ok"]:
            mica_info = result["details"]["mica"]
            flame_info = result["details"]["flame"]
            msg = (
                f"Modelos listos (CPU): mica.onnx {mica_info['input_shape']} -> "
                f"{mica_info['output_shape']} ({mica_info['size_mb']:.1f} MB), "
                f"flame_model.npz v={flame_info['v_template_shape']}, "
                f"shapedirs={flame_info['shapedirs_shape']} ({flame_info['size_mb']:.2f} MB)."
            )
            AI_HEADSHOT_PROPERTIES.set_value(
                "status",
                "Modelos MICA y FLAME verificados (CPU listo)",
                entity_reference=scene,
            )
            AI_HEADSHOT_PROPERTIES.set_value("last_error", "", entity_reference=scene)
            self.report({'INFO'}, msg)
            return {'FINISHED'}

        if result["missing"]:
            missing_str = ", ".join(result["missing"])
            cmd = result["command_hint"]
            AI_HEADSHOT_PROPERTIES.set_value(
                "status",
                "Faltan modelos MICA/FLAME",
                entity_reference=scene,
            )
            AI_HEADSHOT_PROPERTIES.set_value(
                "last_error",
                f"Ejecuta en terminal: {cmd}",
                entity_reference=scene,
            )
            self.report(
                {'WARNING'},
                f"Faltan modelos ({missing_str}). Ejecuta en terminal: {cmd}",
            )
            return {'CANCELLED'}

        err_summary = "; ".join(result["errors"])
        cmd = result["command_hint"]
        AI_HEADSHOT_PROPERTIES.set_value(
            "status",
            "Error de integridad en modelos MICA/FLAME",
            entity_reference=scene,
        )
        AI_HEADSHOT_PROPERTIES.set_value(
            "last_error",
            err_summary[:240],
            entity_reference=scene,
        )
        self.report(
            {'ERROR'},
            f"Error al validar modelos: {err_summary}. Regenera con: {cmd}",
        )
        return {'CANCELLED'}


ClassManager.add_class(MPFB_OT_VerifyHeadshotModelsOperator)
