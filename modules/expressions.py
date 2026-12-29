"""Revive: expression packs from a saved face.

Prompt-driven: each expression is generated with the current SDXL model while the face is kept
with the Fooocus FaceSwap (IP-Adapter Face) path, the same engine as "Keep this face".
No extra models are needed. EXPRESSION_BACKEND is a hook for a future LivePortrait-style
expression transfer backend.
"""
import json
import os
import re
import threading
import time

import numpy as np

import modules.config
from modules import face_library

EXPRESSIONS = {
    'neutral': 'neutral calm expression, relaxed face, looking at the camera',
    'happy': 'happy smiling expression, warm smile',
    'laughing': 'laughing out loud, big open smile, joyful expression',
    'sad': 'sad expression, downturned mouth, sorrowful eyes',
    'angry': 'angry expression, frowning, furrowed brows',
    'surprised': 'surprised shocked expression, wide open eyes, open mouth',
    'thinking': 'thoughtful thinking expression, looking up to the side, hand on chin',
    'crying': 'crying, tears on cheeks, sad expression',
    'winking': 'winking at the camera, playful smile',
    'scared': 'scared frightened expression, fearful eyes',
}

EXPRESSION_BACKEND = 'prompt'  # future: 'liveportrait'


def apply_expression_backend(name, image, face_image):
    """Hook: post-process a generated image with another expression backend (e.g. LivePortrait)."""
    return image


_cancel = threading.Event()


def request_cancel():
    _cancel.set()


def _safe(name):
    return re.sub(r'[^\w\- ]+', '', name or '').strip() or 'face'


def generate_pack(face_name, uploaded_face, selected, extra_prompt, face_strength,
                  base_model, styles, aspect_ratio, sampler, scheduler, cfg, steps=None, seed=None):
    _cancel.clear()
    face_img = None
    label = face_library.sanitize_name(face_name or '')
    if label:
        face_img = face_library.load_face(label)
    if face_img is None and uploaded_face is not None:
        face_img = np.asarray(uploaded_face)[:, :, :3]
        label = label or 'uploaded_face'
    if face_img is None:
        yield [], 'Pick a saved face or upload one first.'
        return
    selected = [e for e in (selected or []) if e in EXPRESSIONS]
    if not selected:
        yield [], 'Select at least one expression.'
        return

    try:
        import torch
        import modules.default_pipeline as pipeline
    except Exception as e:
        yield [], 'Could not load the model pipeline (is the checkpoint downloaded?): ' + str(e)[:200]
        return
    import extras.ip_adapter as ip_adapter
    import extras.face_crop as face_crop
    from modules.util import HWC3, resize_image

    out_dir = os.path.join(modules.config.path_outputs, 'expressions', _safe(label))
    os.makedirs(out_dir, exist_ok=True)

    try:
        width, height = [int(x) for x in str(aspect_ratio).replace(' ', '').split('*')[:2]]
    except Exception:
        width, height = 896, 1152
    if seed is None or int(seed) < 0:
        seed = int(time.time()) % (2 ** 31)
    seed = int(seed)

    results = []
    manifest = {'face': label, 'backend': EXPRESSION_BACKEND, 'model': base_model, 'seed': seed,
                'created': time.strftime('%Y-%m-%d %H:%M:%S'), 'expressions': {}}
    try:
        yield [], 'Loading model ' + str(base_model) + ' ...'
        pipeline.refresh_everything(refiner_model_name='None', base_model_name=base_model, loras=[])
        pipeline.assert_model_integrity()

        clip_vision_path, ip_negative_path, ip_adapter_face_path = modules.config.downloading_ip_adapters('face')
        ip_adapter.load_ip_adapter(clip_vision_path, ip_negative_path, ip_adapter_face_path)

        crop = face_crop.crop_image(HWC3(face_img))
        crop = resize_image(HWC3(crop), width=224, height=224, resize_mode=0)
        face_task = [ip_adapter.preprocess(crop, ip_adapter_path=ip_adapter_face_path), 0.9, float(face_strength)]

        from modules.sdxl_styles import apply_style

        for i, expr in enumerate(selected):
            if _cancel.is_set():
                break
            yield results, f'{i + 1}/{len(selected)}: generating **{expr}** ...'
            prompt = 'portrait of a person, ' + EXPRESSIONS[expr]
            if extra_prompt:
                prompt += ', ' + extra_prompt
            positives = [prompt]
            negatives = ['']
            for s in (styles or []):
                p, n, _ = apply_style(s, positive=prompt)
                positives += p
                negatives += n
            positive_cond = pipeline.clip_encode(texts=positives, pool_top_k=1)
            negative_cond = pipeline.clip_encode(texts=negatives, pool_top_k=1)

            saved_unet = pipeline.final_unet
            pipeline.final_unet = ip_adapter.patch_model(pipeline.final_unet, [face_task])
            try:
                import modules.patch as _rv_patch
                _rv_patch.ensure_patch_settings()  # sampling outside the async worker needs per-PID settings
                imgs = pipeline.process_diffusion(
                    positive_cond=positive_cond, negative_cond=negative_cond, steps=steps or 30, switch=steps or 30,
                    width=width, height=height, image_seed=seed, callback=None,
                    sampler_name=sampler, scheduler_name=scheduler, cfg_scale=float(cfg), disable_preview=True)
            finally:
                pipeline.final_unet = saved_unet
            img = imgs[0] if isinstance(imgs, list) else imgs
            if torch.is_tensor(img):
                img = (img.detach().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
            img = apply_expression_backend(expr, img, face_img)
            from PIL import Image
            path = os.path.join(out_dir, expr + '.png')
            Image.fromarray(np.asarray(img).astype(np.uint8)).save(path)
            results.append((path, expr))
            manifest['expressions'][expr] = {'file': expr + '.png', 'prompt': prompt}
            with open(os.path.join(out_dir, 'manifest.json'), 'w', encoding='utf-8') as f:
                json.dump(manifest, f, indent=2)
            yield list(results), f'{i + 1}/{len(selected)}: **{expr}** done.'
        status = 'Cancelled.' if _cancel.is_set() else 'Done. Saved to ' + out_dir
        yield list(results), status
    except Exception as e:
        yield list(results), 'Expression pack failed: ' + str(e)
