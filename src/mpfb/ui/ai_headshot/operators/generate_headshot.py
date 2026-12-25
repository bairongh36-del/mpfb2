"""Operador de reconstrucción facial métrica en CPU con MICA (ONNX Runtime) y MediaPipe."""

import gc
import math
import os

import bpy
from mathutils import Vector
from mathutils.kdtree import KDTree

from .... import ClassManager
from ....services import LogService
from ....services import ModifierService
from ....services import ObjectService
from ....services import RigService
from ....services import TargetService
from ...mpfboperator import MpfbOperator
from ..ai_headshot_properties import AI_HEADSHOT_PROPERTIES, get_models_status
from .install_deps import get_deps_status

_LOG = LogService.get_logger("ai_headshot.operators.generate_headshot")

_FLAME_TEMP_NAME = "FLAME_Temp_Target"
_HEAD_REGION_VG = "MPFB_Head_Region"
_SHRINKWRAP_MOD_NAME = "MPFB_AIH_Shrinkwrap"
_SMOOTH_MOD_NAME = "MPFB_AIH_CorrectiveSmooth"

# Coordenadas canónicas de referencia ArcFace 112x112 (ojos, punta de nariz, comisuras de boca)
_ARCFACE_REF_112 = (
    (38.2946, 51.6963),
    (73.5318, 51.5014),
    (56.0252, 71.7366),
    (41.5493, 92.3655),
    (70.7299, 92.2041),
)

_MP_LEFT_EYE_INDICES = (33, 133, 159, 145)
_MP_RIGHT_EYE_INDICES = (362, 263, 386, 374)
_MP_NOSE_TIP_INDEX = 1
_MP_LEFT_MOUTH_INDEX = 61
_MP_RIGHT_MOUTH_INDEX = 291

_ONNX_SESSION_CACHE = {"path": None, "mtime": None, "session": None}


def clear_onnx_session_cache():
    """Libera la sesión cacheada de ONNX Runtime y fuerza recolección de memoria."""
    _ONNX_SESSION_CACHE["path"] = None
    _ONNX_SESSION_CACHE["mtime"] = None
    _ONNX_SESSION_CACHE["session"] = None
    gc.collect()


def _get_mica_session(mica_path):
    """Carga y cachea en memoria la sesión CPU de ONNX Runtime para mica.onnx."""
    import onnxruntime as ort  # Lazy import

    mtime = os.path.getmtime(mica_path)
    if (
        _ONNX_SESSION_CACHE["session"] is not None
        and _ONNX_SESSION_CACHE["path"] == mica_path
        and _ONNX_SESSION_CACHE["mtime"] == mtime
    ):
        return _ONNX_SESSION_CACHE["session"]

    session = ort.InferenceSession(mica_path, providers=["CPUExecutionProvider"])
    _ONNX_SESSION_CACHE["path"] = mica_path
    _ONNX_SESSION_CACHE["mtime"] = mtime
    _ONNX_SESSION_CACHE["session"] = session
    return session


def _extract_mediapipe_landmarks(img_bgr):
    """Detecta 468 landmarks faciales y extrae los 5 puntos clave para alineación ArcFace."""
    import cv2  # Lazy import
    import mediapipe as mp  # Lazy import
    import numpy as np  # Lazy import

    height, width = img_bgr.shape[:2]
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as face_mesh:
        results = face_mesh.process(img_rgb)

    if not results or not results.multi_face_landmarks:
        raise ValueError("No se detectó ningún rostro en la fotografía de referencia.")

    raw_landmarks = results.multi_face_landmarks[0].landmark
    landmarks_px = np.array(
        [[lm.x * width, lm.y * height, lm.z * width] for lm in raw_landmarks],
        dtype=np.float32,
    )

    left_eye = landmarks_px[list(_MP_LEFT_EYE_INDICES), :2].mean(axis=0)
    right_eye = landmarks_px[list(_MP_RIGHT_EYE_INDICES), :2].mean(axis=0)
    nose_tip = landmarks_px[_MP_NOSE_TIP_INDEX, :2]
    left_mouth = landmarks_px[_MP_LEFT_MOUTH_INDEX, :2]
    right_mouth = landmarks_px[_MP_RIGHT_MOUTH_INDEX, :2]

    five_keypoints = np.array(
        [left_eye, right_eye, nose_tip, left_mouth, right_mouth],
        dtype=np.float32,
    )
    return landmarks_px, five_keypoints


def _preprocess_arcface_112(img_bgr, five_keypoints):
    """Paso 1: alinea y recorta el rostro a 112x112 RGB normalizado a [-1, 1] en NCHW float32."""
    import cv2  # Lazy import
    import numpy as np  # Lazy import

    src_pts = np.asarray(five_keypoints, dtype=np.float32)
    dst_pts = np.asarray(_ARCFACE_REF_112, dtype=np.float32)

    affine_mat, _ = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.LMEDS)
    if affine_mat is None:
        affine_mat = cv2.getAffineTransform(src_pts[:3], dst_pts[:3])

    aligned_bgr = cv2.warpAffine(img_bgr, affine_mat, (112, 112), borderValue=0.0)
    aligned_rgb = cv2.cvtColor(aligned_bgr, cv2.COLOR_BGR2RGB)
    normalized = (aligned_rgb.astype(np.float32) / 127.5) - 1.0
    tensor_nchw = np.ascontiguousarray(
        np.transpose(normalized, (2, 0, 1))[np.newaxis, ...],
        dtype=np.float32,
    )
    return tensor_nchw


def _run_mica_inference(mica_path, input_tensor):
    """Paso 2: ejecuta MICA ONNX en CPU y devuelve el vector shape_code (300 coeficientes)."""
    import numpy as np  # Lazy import

    session = _get_mica_session(mica_path)
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: input_tensor})
    shape_code = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
    return shape_code


def _decode_flame_mesh_numpy(flame_path, shape_code, intensity):
    """Paso 3: decodifica la malla FLAME (5023 vértices) con NumPy puro y convierte ejes a Blender."""
    import numpy as np  # Lazy import

    with np.load(flame_path) as data:
        if "v_template" not in data or "shapedirs" not in data:
            raise ValueError("flame_model.npz debe contener las matrices 'v_template' y 'shapedirs'.")

        if "faces" in data:
            faces_arr = data["faces"]
        elif "f" in data:
            faces_arr = data["f"]
        else:
            raise ValueError("flame_model.npz debe contener los índices de caras ('faces' o 'f').")

        v_template = np.asarray(data["v_template"], dtype=np.float32)
        shapedirs = np.asarray(data["shapedirs"], dtype=np.float32)
        faces_list = np.asarray(faces_arr, dtype=np.int32).tolist()

    n_coeff = min(300, shapedirs.shape[2], shape_code.shape[0])
    scaled_code = np.asarray(shape_code[:n_coeff], dtype=np.float32) * float(intensity)
    vertices = v_template + np.einsum("ijk,k->ij", shapedirs[:, :, :n_coeff], scaled_code)

    # Conversión FLAME (Y-up, +Z frente) -> Blender (Z-up, -Y frente)
    bl_vertices = np.empty_like(vertices, dtype=np.float32)
    bl_vertices[:, 0] = vertices[:, 0]
    bl_vertices[:, 1] = -vertices[:, 2]
    bl_vertices[:, 2] = vertices[:, 1]
    return bl_vertices, faces_list


def _get_group_vertex_indices(obj, group_name):
    """Devuelve los índices de vértices pertenecientes a un Vertex Group."""
    vg = obj.vertex_groups.get(group_name)
    if vg is None:
        return []
    vg_idx = vg.index
    return [
        v.index for v in obj.data.vertices
        if any(g.group == vg_idx for g in v.groups)
    ]


def _extract_basemesh_head_landmarks(basemesh):
    """Extrae puntos anatómicos de la cabeza del basemesh de MPFB 2 en espacio local."""
    import numpy as np  # Lazy import

    verts = basemesh.data.vertices
    body_indices = _get_group_vertex_indices(basemesh, "body")
    if not body_indices:
        body_indices = [v.index for v in verts]

    body_coords = np.array(
        [[verts[i].co.x, verts[i].co.y, verts[i].co.z] for i in body_indices],
        dtype=np.float32,
    )
    z_min = float(body_coords[:, 2].min())
    z_max = float(body_coords[:, 2].max())
    total_h = max(z_max - z_min, 1e-4)

    def _centroid(group_name):
        idxs = _get_group_vertex_indices(basemesh, group_name)
        if not idxs:
            return None
        pts = np.array([[verts[i].co.x, verts[i].co.y, verts[i].co.z] for i in idxs], dtype=np.float32)
        return pts.mean(axis=0)

    l_eye = _centroid("joint-l-eye")
    r_eye = _centroid("joint-r-eye")
    neck = _centroid("joint-neck")

    if l_eye is None or r_eye is None:
        eye_z = z_max - 0.065 * total_h
        mid_x = float(body_coords[:, 0].mean())
        eye_y = float(body_coords[body_coords[:, 2] >= eye_z - 0.02 * total_h, 1].min())
        offset_x = 0.02 * total_h
        l_eye = np.array([mid_x + offset_x, eye_y, eye_z], dtype=np.float32)
        r_eye = np.array([mid_x - offset_x, eye_y, eye_z], dtype=np.float32)

    if neck is None:
        neck_z = z_max - 0.145 * total_h
        neck_xy = np.array([float((l_eye[0] + r_eye[0]) * 0.5), float((l_eye[1] + r_eye[1]) * 0.5)], dtype=np.float32)
    else:
        neck_z = float(neck[2])
        neck_xy = np.array([float(neck[0]), float(neck[1])], dtype=np.float32)

    eye_mid = (l_eye + r_eye) * 0.5
    eye_span = max(float(abs(l_eye[0] - r_eye[0])), 0.03)
    head_center_z = neck_z + max((z_max - neck_z) * 0.45, 0.04)

    # Punta de nariz: vértice frontal (-Y) cerca de la línea media bajo los ojos
    nose_mask = (
        (np.abs(body_coords[:, 0] - eye_mid[0]) <= eye_span * 0.45)
        & (body_coords[:, 2] >= neck_z + 0.25 * (z_max - neck_z))
        & (body_coords[:, 2] <= eye_mid[2] + 0.01 * total_h)
    )
    nose_candidates = body_coords[nose_mask] if np.any(nose_mask) else body_coords[body_coords[:, 2] >= neck_z]
    nose_tip = nose_candidates[int(np.argmin(nose_candidates[:, 1]))]

    # Mentón: vértice más bajo en la región frontal cercana a la línea media
    chin_mask = (
        (np.abs(body_coords[:, 0] - eye_mid[0]) <= eye_span * 0.6)
        & (body_coords[:, 1] <= nose_tip[1] + eye_span * 1.2)
        & (body_coords[:, 2] >= neck_z)
        & (body_coords[:, 2] <= nose_tip[2])
    )
    chin_candidates = body_coords[chin_mask] if np.any(chin_mask) else nose_candidates
    chin = chin_candidates[int(np.argmin(chin_candidates[:, 2]))]

    head_mask = body_coords[:, 2] >= neck_z
    head_pts = body_coords[head_mask] if np.any(head_mask) else body_coords
    head_radius = max(
        float(np.ptp(head_pts[:, 0])) * 0.5,
        float(np.ptp(head_pts[:, 1])) * 0.5,
        eye_span * 1.2,
    )

    return {
        "landmarks": np.stack([l_eye, r_eye, nose_tip, chin], axis=0).astype(np.float32),
        "eye_mid": eye_mid,
        "nose_tip": nose_tip,
        "chin": chin,
        "neck_z": neck_z,
        "neck_center_xy": neck_xy,
        "head_center_z": head_center_z,
        "head_top_z": z_max,
        "head_radius": head_radius,
        "face_width": max(eye_span * 2.4, 0.12),
        "face_height": max(z_max - neck_z, 0.16),
    }


def _extract_flame_landmarks(bl_verts):
    """Extrae 4 puntos anatómicos equivalentes (ojos, nariz, mentón) de la malla FLAME."""
    import numpy as np  # Lazy import

    z_min = float(bl_verts[:, 2].min())
    z_max = float(bl_verts[:, 2].max())
    x_mid = float(bl_verts[:, 0].mean())
    x_span = max(float(np.ptp(bl_verts[:, 0])), 1e-4)
    height = max(z_max - z_min, 1e-4)

    # Punta de nariz: vértice más frontal (-Y) en la banda central vertical
    nose_band = (
        (np.abs(bl_verts[:, 0] - x_mid) <= 0.12 * x_span)
        & (bl_verts[:, 2] >= z_min + 0.35 * height)
        & (bl_verts[:, 2] <= z_min + 0.72 * height)
    )
    nose_candidates = bl_verts[nose_band] if np.any(nose_band) else bl_verts
    nose_tip = nose_candidates[int(np.argmin(nose_candidates[:, 1]))]

    eye_z_target = nose_tip[2] + 0.16 * height
    eye_half_x = 0.18 * x_span

    def _pick_eye(sign):
        target_x = x_mid + sign * eye_half_x
        mask = (
            (np.abs(bl_verts[:, 0] - target_x) <= 0.08 * x_span)
            & (np.abs(bl_verts[:, 2] - eye_z_target) <= 0.08 * height)
        )
        candidates = bl_verts[mask] if np.any(mask) else bl_verts
        return candidates[int(np.argmin(candidates[:, 1]))]

    l_eye = _pick_eye(1.0)   # +X = izquierda del personaje
    r_eye = _pick_eye(-1.0)  # -X = derecha del personaje

    chin_mask = (
        (np.abs(bl_verts[:, 0] - x_mid) <= 0.16 * x_span)
        & (bl_verts[:, 1] <= nose_tip[1] + 0.55 * (float(bl_verts[:, 1].max()) - nose_tip[1]))
        & (bl_verts[:, 2] <= nose_tip[2])
    )
    chin_candidates = bl_verts[chin_mask] if np.any(chin_mask) else bl_verts
    chin = chin_candidates[int(np.argmin(chin_candidates[:, 2]))]

    return np.stack([l_eye, r_eye, nose_tip, chin], axis=0).astype(np.float32)


def _compute_similarity_transform(src_pts, dst_pts):
    """Calcula escala uniforme, rotación propia (det=+1) y traslación (Procrustes/Kabsch)."""
    import numpy as np  # Lazy import

    src_mean = src_pts.mean(axis=0)
    dst_mean = dst_pts.mean(axis=0)
    src_c = src_pts - src_mean
    dst_c = dst_pts - dst_mean

    n = float(src_pts.shape[0])
    cov = (src_c.T @ dst_c) / max(n, 1.0)
    u_mat, s_vals, vt_mat = np.linalg.svd(cov)

    rot = vt_mat.T @ u_mat.T
    if np.linalg.det(rot) < 0.0:
        vt_mat = vt_mat.copy()
        s_vals = s_vals.copy()
        vt_mat[-1, :] *= -1.0
        s_vals[-1] *= -1.0
        rot = vt_mat.T @ u_mat.T

    var_src = float(np.sum(src_c ** 2) / max(n, 1.0))
    scale = float(np.sum(s_vals) / max(var_src, 1e-12))
    translation = dst_mean - scale * (rot @ src_mean)
    return scale, rot.astype(np.float32), translation.astype(np.float32)


def _smoothstep(value):
    t = max(0.0, min(1.0, float(value)))
    return t * t * (3.0 - 2.0 * t)


def _build_mpfb_head_region_vgroup(basemesh, head_info):
    """Crea MPFB_Head_Region restringido a 'body' con caída suave hacia el cuello."""
    neck_z = head_info["neck_z"]
    head_center_z = head_info["head_center_z"]
    neck_cx, neck_cy = float(head_info["neck_center_xy"][0]), float(head_info["neck_center_xy"][1])
    head_radius = max(float(head_info["head_radius"]), 0.05)
    z_span = max(head_center_z - neck_z, 1e-4)

    if _HEAD_REGION_VG in basemesh.vertex_groups:
        basemesh.vertex_groups.remove(basemesh.vertex_groups[_HEAD_REGION_VG])
    head_vg = basemesh.vertex_groups.new(name=_HEAD_REGION_VG)

    body_indices = _get_group_vertex_indices(basemesh, "body")
    if not body_indices:
        body_indices = [v.index for v in basemesh.data.vertices]

    verts = basemesh.data.vertices
    weighted_count = 0
    for idx in body_indices:
        co = verts[idx].co
        if co.z <= neck_z:
            continue

        z_norm = (co.z - neck_z) / z_span
        weight = _smoothstep(z_norm)

        if z_norm < 0.5:
            radial_dist = math.sqrt((co.x - neck_cx) ** 2 + (co.y - neck_cy) ** 2)
            radial_t = (head_radius * 1.5 - radial_dist) / max(head_radius * 0.6, 1e-4)
            weight *= _smoothstep(radial_t)

        if weight > 1e-4:
            head_vg.add([idx], float(weight), 'REPLACE')
            weighted_count += 1

    return head_vg, weighted_count


def _propagate_head_displacement_to_helpers(basemesh, body_indices, helper_indices, pre_body_coords):
    """Propaga el desplazamiento suave de la cabeza hacia JointCubes y HelperGeometry."""
    if not body_indices or not helper_indices:
        return

    verts = basemesh.data.vertices
    moved_indices = []
    moved_pre = []
    moved_disp = []
    for i, v_idx in enumerate(body_indices):
        disp = verts[v_idx].co - pre_body_coords[i]
        if disp.length > 1e-6:
            moved_indices.append(v_idx)
            moved_pre.append(pre_body_coords[i])
            moved_disp.append(disp)

    if not moved_indices:
        return

    kd = KDTree(len(moved_indices))
    for kd_idx, pre_co in enumerate(moved_pre):
        kd.insert(pre_co, kd_idx)
    kd.balance()

    k = min(12, len(moved_indices))
    for h_idx in helper_indices:
        h_co = verts[h_idx].co
        nearest = kd.find_n(h_co, k)
        if not nearest or nearest[0][2] > 0.15:
            continue
        weighted_disp = Vector((0.0, 0.0, 0.0))
        total_weight = 0.0
        for _co, kd_idx, dist in nearest:
            w = 1.0 / (dist * dist + 1e-8)
            weighted_disp += moved_disp[kd_idx] * w
            total_weight += w
        if total_weight > 0.0:
            verts[h_idx].co = h_co + (weighted_disp / total_weight)

    basemesh.data.update()


def _transfer_flame_to_basemesh(context, basemesh, aligned_verts, faces, head_info, smooth_iterations):
    """Paso 4: proyecta la topología del rostro MPFB 2 sobre FLAME_Temp_Target y lo elimina."""
    if context.active_object is not None and context.active_object.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT', toggle=False)

    temp_mesh = bpy.data.meshes.new(_FLAME_TEMP_NAME)
    temp_mesh.from_pydata(aligned_verts.tolist(), [], faces)
    temp_mesh.update()

    temp_obj = bpy.data.objects.new(_FLAME_TEMP_NAME, temp_mesh)
    temp_obj.matrix_world = basemesh.matrix_world.copy()
    temp_obj.hide_render = True
    context.scene.collection.objects.link(temp_obj)

    saved_modifiers = [(mod, mod.show_viewport) for mod in basemesh.modifiers]
    temp_modifier_names = []

    try:
        if basemesh.data.shape_keys and len(basemesh.data.shape_keys.key_blocks) > 0:
            TargetService.bake_targets(basemesh)

        _build_mpfb_head_region_vgroup(basemesh, head_info)

        body_indices = _get_group_vertex_indices(basemesh, "body")
        jc_indices = _get_group_vertex_indices(basemesh, "JointCubes")
        hg_indices = _get_group_vertex_indices(basemesh, "HelperGeometry")
        helper_indices = list(set(jc_indices + hg_indices))
        pre_body_coords = [basemesh.data.vertices[i].co.copy() for i in body_indices]

        for mod, _was_visible in saved_modifiers:
            mod.show_viewport = False

        shrinkwrap = ModifierService.create_modifier(
            basemesh, _SHRINKWRAP_MOD_NAME, 'SHRINKWRAP', move_to_top=True
        )
        temp_modifier_names.append(shrinkwrap.name)
        shrinkwrap.wrap_method = 'NEAREST_SURFACEPOINT'
        shrinkwrap.wrap_mode = 'ON_SURFACE'
        shrinkwrap.target = temp_obj
        shrinkwrap.vertex_group = _HEAD_REGION_VG

        smooth = None
        if smooth_iterations > 0:
            shrinkwrap.show_viewport = False
            smooth = ModifierService.create_modifier(
                basemesh, _SMOOTH_MOD_NAME, 'CORRECTIVE_SMOOTH', move_to_top=False
            )
            temp_modifier_names.append(smooth.name)

            with context.temp_override(object=basemesh):
                while basemesh.modifiers.find(smooth.name) > 1:
                    bpy.ops.object.modifier_move_up(modifier=smooth.name)

            smooth.smooth_type = 'LENGTH_WEIGHTED'
            smooth.iterations = int(smooth_iterations)
            smooth.rest_source = 'BIND'
            smooth.vertex_group = _HEAD_REGION_VG

            with context.temp_override(
                object=basemesh,
                active_object=basemesh,
                selected_objects=[basemesh],
                selected_editable_objects=[basemesh],
            ):
                bpy.ops.object.correctivesmooth_bind(modifier=smooth.name)

            if not smooth.is_bind:
                smooth.rest_source = 'ORCO'
                smooth.use_only_smooth = True

            shrinkwrap.show_viewport = True

        ObjectService.deselect_and_deactivate_all()
        ObjectService.activate_blender_object(basemesh, context=context)

        apply_order = [shrinkwrap.name]
        if smooth is not None:
            apply_order.append(smooth.name)

        with context.temp_override(
            object=basemesh,
            active_object=basemesh,
            selected_objects=[basemesh],
            selected_editable_objects=[basemesh],
        ):
            for mod_name in apply_order:
                bpy.ops.object.modifier_apply(modifier=mod_name)
                if mod_name in temp_modifier_names:
                    temp_modifier_names.remove(mod_name)

        _propagate_head_displacement_to_helpers(basemesh, body_indices, helper_indices, pre_body_coords)
    finally:
        for mod_name in list(temp_modifier_names):
            mod = basemesh.modifiers.get(mod_name)
            if mod is not None:
                basemesh.modifiers.remove(mod)

        for mod, was_visible in saved_modifiers:
            try:
                mod.show_viewport = was_visible
            except ReferenceError:
                pass

        if temp_obj is not None:
            bpy.data.objects.remove(temp_obj, do_unlink=True)
        if temp_mesh is not None and getattr(temp_mesh, "users", 0) == 0:
            bpy.data.meshes.remove(temp_mesh)

    context.view_layer.update()


def _run_mediapipe_fast_mode(basemesh, landmarks_px, intensity):
    """Modo de respaldo rápido basado en proporciones biométricas 2.5D y targets de MPFB 2."""
    import numpy as np  # Lazy import

    def _dist(i, j):
        return float(np.linalg.norm(landmarks_px[i, :2] - landmarks_px[j, :2]))

    eye_dist = max(_dist(33, 263), 1e-4)
    face_width = _dist(234, 454) / eye_dist
    face_height = _dist(10, 152) / eye_dist
    nose_width = _dist(48, 278) / eye_dist
    nose_len = _dist(168, 1) / eye_dist
    mouth_width = _dist(61, 291) / eye_dist
    jaw_width = _dist(172, 397) / eye_dist

    def _delta(actual, ref, gain=1.8):
        val = (actual - ref) * gain * float(intensity)
        return max(-0.8, min(0.8, val))

    target_weights = {
        "head-scale-horiz": _delta(face_width, 1.55, 1.5),
        "head-scale-vert": _delta(face_height, 1.95, 1.2),
        "nose-width1": _delta(nose_width, 0.36, 2.5),
        "nose-scale-vert": _delta(nose_len, 0.45, 2.0),
        "mouth-scale-horiz": _delta(mouth_width, 0.52, 2.2),
        "chin-width": _delta(jaw_width, 1.15, 1.8),
    }

    applied = 0
    for base_name, weight in target_weights.items():
        if abs(weight) < 0.02:
            continue
        suffix = "-incr" if weight > 0 else "-decr"
        full_path = TargetService.target_full_path(base_name + suffix)
        if full_path:
            TargetService.load_target(basemesh, full_path, weight=abs(weight))
            applied += 1
    return applied


def _srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _sample_skin_and_hair_colors(img_bgr, landmarks_px):
    """Muestrea el color mediano de piel (mejillas/frente) y cabello superior en RGB lineal."""
    import numpy as np  # Lazy import

    h, w = img_bgr.shape[:2]

    def _sample_patch(cx, cy, radius=6):
        x0 = max(0, int(cx) - radius)
        x1 = min(w, int(cx) + radius)
        y0 = max(0, int(cy) - radius)
        y1 = min(h, int(cy) + radius)
        if x1 <= x0 or y1 <= y0:
            return (0.5, 0.35, 0.25)
        patch = img_bgr[y0:y1, x0:x1]
        med_bgr = np.median(patch.reshape(-1, 3), axis=0) / 255.0
        return (
            _srgb_to_linear(float(med_bgr[2])),
            _srgb_to_linear(float(med_bgr[1])),
            _srgb_to_linear(float(med_bgr[0])),
        )

    skin_samples = [_sample_patch(landmarks_px[idx, 0], landmarks_px[idx, 1]) for idx in (10, 50, 280)]
    skin_rgb = tuple(sum(s[c] for s in skin_samples) / len(skin_samples) for c in range(3))

    forehead = landmarks_px[10, :2]
    chin = landmarks_px[152, :2]
    hair_y = forehead[1] - 0.18 * max(float(chin[1] - forehead[1]), 20.0)
    hair_rgb = _sample_patch(forehead[0], hair_y, radius=8)
    return skin_rgb, hair_rgb


def _ensure_principled_material(obj, mat_name):
    """Obtiene o crea un material Principled BSDF asignado al objeto."""
    if obj.data.materials and len(obj.data.materials) > 0 and obj.data.materials[0] is not None:
        mat = obj.data.materials[0]
        if mat.use_nodes and mat.node_tree is not None:
            for node in mat.node_tree.nodes:
                if node.type == 'BSDF_PRINCIPLED':
                    return mat, node

    mat = bpy.data.materials.new(name=mat_name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out_node = nodes.new(type='ShaderNodeOutputMaterial')
    out_node.location = (300, 0)
    bsdf_node = nodes.new(type='ShaderNodeBsdfPrincipled')
    bsdf_node.location = (0, 0)
    links.new(bsdf_node.outputs['BSDF'], out_node.inputs['Surface'])

    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return mat, bsdf_node


def _apply_skin_and_optional_projection(basemesh, image_path, skin_rgb, project_texture, head_info):
    """Aplica tono de piel y proyección UV frontal opcional desde la fotografía."""
    mat, bsdf = _ensure_principled_material(basemesh, f"{basemesh.name}_AIH_Skin")
    rgba = (skin_rgb[0], skin_rgb[1], skin_rgb[2], 1.0)
    if "Base Color" in bsdf.inputs:
        bsdf.inputs["Base Color"].default_value = rgba

    if not project_texture:
        return False

    mesh = basemesh.data
    if not mesh.uv_layers or len(mesh.uv_layers) == 0:
        uv_layer = mesh.uv_layers.new(name="UVMap")
    else:
        uv_layer = mesh.uv_layers.active or mesh.uv_layers[0]

    # Proyección ortográfica frontal determinista (funciona incluso sin viewport 3D activo)
    eye_mid = head_info["eye_mid"]
    half_w = max(float(head_info["face_width"]) * 0.6, 0.08)
    z_min = float(head_info["neck_z"])
    z_max = float(head_info["head_top_z"])
    z_span = max(z_max - z_min, 0.1)

    uv_data = uv_layer.data
    verts = mesh.vertices
    for poly in mesh.polygons:
        for loop_idx in poly.loop_indices:
            v_idx = mesh.loops[loop_idx].vertex_index
            co = verts[v_idx].co
            if co.z >= z_min and co.y <= eye_mid[1] + half_w * 0.8:
                u = max(0.0, min(1.0, 0.5 + (co.x - float(eye_mid[0])) / (2.0 * half_w)))
                v = max(0.0, min(1.0, (co.z - z_min) / z_span))
                uv_data[loop_idx].uv = (u, v)

    image = bpy.data.images.load(image_path, check_existing=True)
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    tex_node = nodes.new(type='ShaderNodeTexImage')
    tex_node.location = (-450, 120)
    tex_node.image = image
    tex_node.extension = 'CLIP'

    mix_node = nodes.new(type='ShaderNodeMix')
    mix_node.data_type = 'RGBA'
    mix_node.location = (-200, 80)
    mix_node.inputs[0].default_value = 0.85
    mix_node.inputs[6].default_value = rgba
    links.new(tex_node.outputs['Color'], mix_node.inputs[7])
    links.new(mix_node.outputs[2], bsdf.inputs['Base Color'])
    return True


def _generate_basic_3d_hair(context, basemesh, hair_rgb, head_info):
    """Genera un casquete de cabello 3D básico sobre la parte superior de la cabeza."""
    source_indices = set(_get_group_vertex_indices(basemesh, "helper-hair"))
    if not source_indices:
        hair_z_cut = float(head_info["eye_mid"][2]) + 0.22 * float(head_info["face_height"])
        body_indices = _get_group_vertex_indices(basemesh, "body") or [v.index for v in basemesh.data.vertices]
        source_indices = {i for i in body_indices if basemesh.data.vertices[i].co.z >= hair_z_cut}

    if not source_indices:
        return None

    old_to_new = {}
    new_verts = []
    new_faces = []
    src_verts = basemesh.data.vertices

    for poly in basemesh.data.polygons:
        if all(v_idx in source_indices for v_idx in poly.vertices):
            mapped = []
            for v_idx in poly.vertices:
                if v_idx not in old_to_new:
                    old_to_new[v_idx] = len(new_verts)
                    co = src_verts[v_idx].co
                    new_verts.append((co.x, co.y, co.z))
                mapped.append(old_to_new[v_idx])
            new_faces.append(tuple(mapped))

    if not new_faces:
        return None

    hair_name = f"{basemesh.name}_AI_Hair"
    hair_mesh = bpy.data.meshes.new(hair_name)
    hair_mesh.from_pydata(new_verts, [], new_faces)
    hair_mesh.update()

    hair_obj = bpy.data.objects.new(hair_name, hair_mesh)
    hair_obj.matrix_world = basemesh.matrix_world.copy()
    context.scene.collection.objects.link(hair_obj)

    solidify = hair_obj.modifiers.new("Hair Thickness", 'SOLIDIFY')
    solidify.thickness = 0.008
    solidify.offset = 1.0

    _, bsdf = _ensure_principled_material(hair_obj, f"{hair_name}_Mat")
    if "Base Color" in bsdf.inputs:
        bsdf.inputs["Base Color"].default_value = (hair_rgb[0], hair_rgb[1], hair_rgb[2], 1.0)
    if "Roughness" in bsdf.inputs:
        bsdf.inputs["Roughness"].default_value = 0.55

    rig = ObjectService.find_object_of_type_amongst_nearest_relatives(basemesh, "Skeleton")
    if rig is not None:
        hair_obj.parent = rig
        RigService.ensure_armature_modifier(hair_obj, rig, move_to_top=True)
    else:
        hair_obj.parent = basemesh

    return hair_obj


def _refit_rig_if_present(context, basemesh, operator):
    """Ejecuta RigService.refit_existing_armature si el basemesh tiene un esqueleto asociado."""
    rig = ObjectService.find_object_of_type_amongst_nearest_relatives(basemesh, "Skeleton")
    if rig is None:
        return False

    ObjectService.deselect_and_deactivate_all()
    ObjectService.activate_blender_object(basemesh, context=context)
    if basemesh.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT', toggle=False)

    try:
        RigService.refit_existing_armature(rig, basemesh)
        return True
    except ValueError as exc:
        _LOG.warn("Could not refit existing armature", exc)
        if operator is not None:
            operator.report({'WARNING'}, f"No se pudo reajustar el rig automáticamente: {exc}")
        return False


class MPFB_OT_GenerateHeadshotOperator(MpfbOperator):
    """Reconstruye el rostro del humano MPFB 2 en CPU usando MICA ONNX o MediaPipe."""

    bl_idname = "mpfb.generate_headshot"
    bl_label = "Generar Headshot 3D (CPU)"
    bl_description = (
        "Reconstruye la geometría facial 3D desde una foto en CPU usando MICA (ONNX Runtime) "
        "y NumPy o el respaldo MediaPipe Rápido, con textura y refit de rig"
    )
    bl_options = {'REGISTER', 'UNDO'}

    def get_logger(self):
        return _LOG

    @classmethod
    def poll(cls, context):
        _LOG.enter()
        if context is None or getattr(context, "active_object", None) is None:
            return False
        return (
            ObjectService.find_object_of_type_amongst_nearest_relatives(
                context.active_object, "Basemesh"
            )
            is not None
        )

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

        engine = str(AI_HEADSHOT_PROPERTIES.get_value("engine", "MEDIAPIPE_FAST", entity_reference=scene))
        raw_image = str(AI_HEADSHOT_PROPERTIES.get_value("image_path", "", entity_reference=scene) or "").strip()
        intensity = float(AI_HEADSHOT_PROPERTIES.get_value("identity_intensity", 1.0, entity_reference=scene))
        smooth_iters = int(AI_HEADSHOT_PROPERTIES.get_value("smooth_iterations", 5, entity_reference=scene))
        project_texture = bool(AI_HEADSHOT_PROPERTIES.get_value("project_texture", True, entity_reference=scene))
        generate_hair = bool(AI_HEADSHOT_PROPERTIES.get_value("generate_hair", False, entity_reference=scene))

        image_path = (
            bpy.path.abspath(raw_image)
            if hasattr(bpy, "path") and hasattr(bpy.path, "abspath")
            else raw_image
        )
        if not image_path or not os.path.isfile(image_path):
            msg = "Selecciona una fotografía de referencia válida en disco."
            AI_HEADSHOT_PROPERTIES.set_value("last_error", msg, entity_reference=scene)
            AI_HEADSHOT_PROPERTIES.set_value("status", "Falta fotografía", entity_reference=scene)
            self.report({'ERROR'}, msg)
            return {'CANCELLED'}

        deps = get_deps_status(force_refresh=True)
        if not deps["cv2"] or not deps["mediapipe"]:
            msg = "Faltan opencv-python-headless o mediapipe. Pulsa 'Instalar Dependencias CPU'."
            AI_HEADSHOT_PROPERTIES.set_value("last_error", msg, entity_reference=scene)
            AI_HEADSHOT_PROPERTIES.set_value("status", "Faltan dependencias", entity_reference=scene)
            self.report({'ERROR'}, msg)
            return {'CANCELLED'}

        models = get_models_status()
        if engine == "MICA_ONNX":
            if not deps["onnxruntime"]:
                msg = "Falta onnxruntime (CPU). Pulsa 'Instalar Dependencias CPU'."
                AI_HEADSHOT_PROPERTIES.set_value("last_error", msg, entity_reference=scene)
                self.report({'ERROR'}, msg)
                return {'CANCELLED'}
            if not models["ready"]:
                missing_files = []
                if not models["has_mica"]:
                    missing_files.append("mica.onnx")
                if not models["has_flame"]:
                    missing_files.append("flame_model.npz")
                msg = (
                    f"Faltan archivos del modelo MICA en models/: {', '.join(missing_files)}. "
                    "Colócalos en la carpeta o cambia al motor MediaPipe Rápido."
                )
                AI_HEADSHOT_PROPERTIES.set_value("last_error", msg, entity_reference=scene)
                AI_HEADSHOT_PROPERTIES.set_value("status", "Faltan modelos MICA", entity_reference=scene)
                self.report({'ERROR'}, msg)
                return {'CANCELLED'}

        rig = ObjectService.find_object_of_type_amongst_nearest_relatives(basemesh, "Skeleton")
        saved_pose_position = None
        if rig is not None and hasattr(rig.data, "pose_position"):
            saved_pose_position = rig.data.pose_position
            rig.data.pose_position = 'REST'

        img_bgr = None
        landmarks_px = None
        five_kps = None
        arcface_tensor = None
        shape_code = None
        flame_verts = None
        aligned_verts = None

        try:
            import cv2  # Lazy import
            import numpy as np  # Lazy import

            AI_HEADSHOT_PROPERTIES.set_value("last_error", "", entity_reference=scene)
            AI_HEADSHOT_PROPERTIES.set_value("status", "Detectando landmarks faciales...", entity_reference=scene)

            img_bgr = cv2.imread(image_path)
            if img_bgr is None:
                raise ValueError("OpenCV no pudo leer la fotografía seleccionada.")

            landmarks_px, five_kps = _extract_mediapipe_landmarks(img_bgr)
            head_info = _extract_basemesh_head_landmarks(basemesh)

            if engine == "MICA_ONNX":
                AI_HEADSHOT_PROPERTIES.set_value("status", "Ejecutando inferencia MICA (CPU)...", entity_reference=scene)
                arcface_tensor = _preprocess_arcface_112(img_bgr, five_kps)
                shape_code = _run_mica_inference(models["mica_path"], arcface_tensor)
                flame_verts, flame_faces = _decode_flame_mesh_numpy(
                    models["flame_path"], shape_code, intensity
                )
                flame_lm = _extract_flame_landmarks(flame_verts)
                scale, rot, translation = _compute_similarity_transform(
                    flame_lm, head_info["landmarks"]
                )
                aligned_verts = (scale * (flame_verts @ rot.T) + translation).astype(np.float32)
                _transfer_flame_to_basemesh(
                    context, basemesh, aligned_verts, flame_faces, head_info, smooth_iters
                )
            else:
                AI_HEADSHOT_PROPERTIES.set_value("status", "Aplicando MediaPipe Rápido...", entity_reference=scene)
                _run_mediapipe_fast_mode(basemesh, landmarks_px, intensity)

            skin_rgb, hair_rgb = _sample_skin_and_hair_colors(img_bgr, landmarks_px)
            projected = _apply_skin_and_optional_projection(
                basemesh, image_path, skin_rgb, project_texture, head_info
            )

            rig_refitted = _refit_rig_if_present(context, basemesh, self)

            hair_result = None
            if generate_hair:
                from .generate_hair import generate_3d_hair_from_photo

                hair_density = int(AI_HEADSHOT_PROPERTIES.get_value("hair_density", 60, entity_reference=scene))
                hair_thickness = float(AI_HEADSHOT_PROPERTIES.get_value("hair_thickness", 0.012, entity_reference=scene))
                hair_use_override = bool(
                    AI_HEADSHOT_PROPERTIES.get_value("hair_use_color_override", False, entity_reference=scene)
                )
                hair_color_override = AI_HEADSHOT_PROPERTIES.get_value(
                    "hair_color_override", (0.12, 0.08, 0.05), entity_reference=scene
                )
                AI_HEADSHOT_PROPERTIES.set_value("status", "Generando cabello 3D (CPU)...", entity_reference=scene)
                hair_result = generate_3d_hair_from_photo(
                    context=context,
                    basemesh=basemesh,
                    image_path=image_path,
                    strand_count=hair_density,
                    strand_thickness=hair_thickness,
                    use_color_override=hair_use_override,
                    color_override=hair_color_override,
                    img_bgr=img_bgr,
                    landmarks_px=landmarks_px,
                    head_info=head_info,
                    scene=scene,
                )

            summary = f"Headshot 3D completado ({engine})"
            if projected:
                summary += " | textura proyectada"
            if rig_refitted:
                summary += " | rig reajustado"
            if hair_result is not None and hair_result.get("strands_obj") is not None:
                summary += f" | cabello 3D ({hair_result['analysis']['length_label']})"

            AI_HEADSHOT_PROPERTIES.set_value("status", summary, entity_reference=scene)
            self.report({'INFO'}, summary)
            return {'FINISHED'}
        except Exception as exc:
            _LOG.error("AI Headshot CPU failed", exc)
            AI_HEADSHOT_PROPERTIES.set_value("status", "Error en Headshot CPU", entity_reference=scene)
            AI_HEADSHOT_PROPERTIES.set_value("last_error", str(exc), entity_reference=scene)
            self.report({'ERROR'}, f"Error en AI Headshot CPU: {exc}")
            return {'CANCELLED'}
        finally:
            if rig is not None and saved_pose_position is not None:
                try:
                    rig.data.pose_position = saved_pose_position
                except ReferenceError:
                    pass
            # Liberación explícita de tensores/arrays temporales
            del img_bgr, landmarks_px, five_kps, arcface_tensor, shape_code, flame_verts, aligned_verts
            gc.collect()


ClassManager.add_class(MPFB_OT_GenerateHeadshotOperator)
