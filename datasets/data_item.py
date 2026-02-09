import math
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

TARGET_FPS = 25


def detect_source_fps(dataset_name: str, frame_count: int) -> int:
    """Infer source fps using dataset name hints or frame count fallback."""
    name = (dataset_name or '').lower()
    if 'seamless' in name or 'dialogue' in name:
        return 30
    if 'multimodal' in name:
        return 20
    if 'mead' in name:
        return 25
    return 20 if frame_count < 3000 else 25


def resample_sequence(seq: Optional[np.ndarray], src_fps: int, target_fps: int = TARGET_FPS) -> Optional[np.ndarray]:
    """Linearly resample a temporal sequence to target fps."""
    if seq is None:
        return None
    seq = np.asarray(seq)
    if seq.ndim == 1:
        seq = seq[:, None]
        squeeze_back = True
    else:
        squeeze_back = False

    if src_fps == target_fps or seq.shape[0] == 0:
        return seq.squeeze(-1) if squeeze_back else seq

    target_len = int(np.round(seq.shape[0] * target_fps / float(src_fps)))
    target_len = max(target_len, 1)
    src_idx = np.linspace(0, seq.shape[0] - 1, seq.shape[0])
    tgt_idx = np.linspace(0, seq.shape[0] - 1, target_len)
    resampled = np.stack([np.interp(tgt_idx, src_idx, seq[..., i]) for i in range(seq.shape[-1])], axis=-1)
    resampled = resampled.astype(np.float32)
    return resampled.squeeze(-1) if squeeze_back else resampled


def _select_first_available(data: Dict[str, Any], keys) -> Optional[np.ndarray]:
    for key in keys:
        if key in data:
            return data[key]
    return None


def _to_time_feature(seq: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if seq is None:
        return None
    arr = np.asarray(seq)
    if arr.ndim == 1:
        arr = arr[:, None]
    elif arr.ndim >= 2:
        arr = arr.reshape(arr.shape[0], -1)
    return arr.astype(np.float32)


def _slice_or_pad(arr: np.ndarray, dim: int) -> np.ndarray:
    if arr.shape[-1] >= dim:
        return arr[..., :dim]
    pad_width = dim - arr.shape[-1]
    return np.pad(arr, ((0, 0), (0, pad_width)), mode='constant')


def load_flame_coefficients(npz_path: Path, dataset_name: str, target_fps: int = TARGET_FPS) -> Dict[str, Any]:
    """Load FLAME coefficients with unified schema (exp, jaw, neck, pose, shape)."""
    data = dict(np.load(npz_path, allow_pickle=True))
    is_digital_human = 'expcode' in data

    if is_digital_human:
        exp = _to_time_feature(data['expcode'])
        posecode = _to_time_feature(data['posecode'])
        shape = data.get('shapecode')
        jaw = posecode[:, 3:4] if posecode is not None and posecode.shape[1] >= 4 else None
        neck_raw = None
    else:
        exp = _select_first_available(data, ['expr', 'exp', 'expression_params'])
        jaw_raw = _select_first_available(data, ['jaw_pose', 'jaw', 'jaw_params'])
        neck_raw = _select_first_available(data, ['neck_pose', 'neck', 'pose_params'])
        shape = _select_first_available(data, ['shape', 'shapecode', 'shape_params'])

        exp = _to_time_feature(exp)
        jaw_raw = _to_time_feature(jaw_raw)
        neck_raw = _to_time_feature(neck_raw)

        if jaw_raw is None and 'pose' in data:
            pose_arr = _to_time_feature(data['pose'])
            if pose_arr is not None and pose_arr.shape[1] >= 4:
                jaw_raw = pose_arr[:, 3:4]
        if jaw_raw is None and 'posecode' in data:
            posecode = _to_time_feature(data['posecode'])
            if posecode is not None and posecode.shape[1] >= 4:
                jaw_raw = posecode[:, 3:4]
        jaw = _slice_or_pad(jaw_raw, 1) if jaw_raw is not None else None

    if exp is None:
        raise KeyError(f'Cannot find expression coefficients in {npz_path}')

    exp = _to_time_feature(exp)
    if exp.shape[1] < 50:
        raise ValueError(f'Expression dim < 50 in {npz_path}: {exp.shape}')
    exp = exp[:, :50]

    frame_count = exp.shape[0]
    src_fps = detect_source_fps(dataset_name, frame_count)

    exp = resample_sequence(exp, src_fps, target_fps)
    jaw = resample_sequence(jaw, src_fps, target_fps)
    neck = resample_sequence(neck_raw, src_fps, target_fps)

    if jaw is None:
        jaw = np.zeros((exp.shape[0], 1), dtype=np.float32)
    else:
        jaw = _slice_or_pad(jaw, 1)
        jaw = jaw.astype(np.float32)

    if neck is None:
        neck = np.zeros((exp.shape[0], 3), dtype=np.float32)
    else:
        neck = _slice_or_pad(neck, 3)
        neck = neck.astype(np.float32)

    pose = np.zeros((exp.shape[0], 6), dtype=np.float32)
    pose[:, 3:4] = jaw[:, :1]

    if shape is None:
        shape_vec = np.zeros((100,), dtype=np.float32)
    else:
        shape = np.asarray(shape)
        if shape.ndim > 1:
            shape_vec = shape[0].reshape(-1)
        else:
            shape_vec = shape.reshape(-1)
        if shape_vec.shape[0] < 100:
            shape_vec = np.pad(shape_vec, (0, 100 - shape_vec.shape[0]), mode='constant')
        shape_vec = shape_vec[:100]
        shape_vec = shape_vec.astype(np.float32)

    return {
        'exp': exp.astype(np.float32),
        'jaw': jaw,
        'neck': neck,
        'pose': pose,
        'shape': shape_vec,
        'fps': target_fps,
        'dataset': dataset_name,
    }


def build_style_id(meta: Dict[str, Any]) -> Optional[str]:
    """Construct STYLE_ID string if speaker/emotion are available."""
    if 'style_id' in meta and meta['style_id']:
        return meta['style_id']
    speaker = meta.get('speaker_id') or meta.get('speaker') or meta.get('spk_id')
    emotion = meta.get('emotion') or meta.get('emo') or meta.get('emotion_id')

    # Handle case where speaker_id is a list like ['W024', 'happy']
    if isinstance(speaker, list) and len(speaker) >= 2:
        speaker, emotion = speaker[0], speaker[1]

    if speaker is None or emotion is None:
        return None
    return f'["{speaker}", "{emotion}"]_passionate'
