"""Revive: cheap SDXL-family checkpoint type detection from the safetensors header / filename."""
import json
import os
import struct


def _read_header(path):
    try:
        with open(path, 'rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]
            if n <= 0 or n > 200 * 1024 * 1024:
                return {}
            return json.loads(f.read(n))
    except Exception:
        return {}


def detect_model_type(path: str) -> str:
    """Returns a human readable type such as 'SDXL', 'Pony (SDXL)', 'Illustrious (SDXL)', 'SD 1.5', 'Flux'."""
    name = os.path.basename(path).lower()
    if not path.lower().endswith('.safetensors'):
        return 'Unknown (not .safetensors)'
    header = _read_header(path)
    keys = [k for k in header.keys() if k != '__metadata__']
    meta = header.get('__metadata__', {}) or {}

    is_sdxl = any(k.startswith('conditioner.embedders.1.') for k in keys)
    has_te2 = any('text_encoder_2' in k for k in keys)  # diffusers format
    is_sd15 = (not is_sdxl) and any(k.startswith('cond_stage_model.') for k in keys) and \
        any(k.startswith('model.diffusion_model.') for k in keys)
    is_flux = any('double_blocks.' in k or 'single_blocks.' in k for k in keys) or \
        any(k.startswith('transformer_blocks.') and 'attn.to_out' in k for k in keys)
    v_pred = 'v_pred' in keys or str(meta.get('modelspec.sai_model_spec.prediction_type', '')).startswith('v')

    if is_flux and not is_sdxl:
        return 'Flux (not supported yet, planned for phase 2)'
    if is_sd15 and not is_sdxl:
        return 'SD 1.5 (only supported as refiner)'
    if is_sdxl or has_te2:
        family = 'SDXL'
        blob = (name + ' ' + json.dumps(meta)[:20000]).lower()
        if 'pony' in blob:
            family = 'Pony (SDXL)'
        elif 'noob' in blob:
            family = 'NoobAI (Illustrious/SDXL)'
        elif 'illustrious' in blob or 'illust' in name:
            family = 'Illustrious (SDXL)'
        elif 'playground' in blob:
            family = 'Playground v2.5 (SDXL)'
        if v_pred:
            family += ', v-prediction'
        return family
    return 'Unknown architecture'
