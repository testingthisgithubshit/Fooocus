"""Revive: simple named face library.

Each saved face is a folder under faces/<name>/ containing:
  - reference.png   the reference image the user uploaded
  - face.png        the cropped face (same crop the FaceSwap IP-Adapter path uses)
  - embedding.pt    cached CLIP-Vision embedding of the face, written lazily on first use
  - face.json       small metadata file (name, created time)
"""
import json
import os
import re
import shutil
import time

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FACES_DIR = os.path.join(ROOT, 'faces')

_SAFE_NAME = re.compile(r'[^\w\- ]+', re.UNICODE)


def sanitize_name(name: str) -> str:
    name = (name or '').strip()
    name = _SAFE_NAME.sub('', name).strip()
    return name[:64]


def _face_dir(name: str) -> str:
    return os.path.join(FACES_DIR, sanitize_name(name))


def list_faces() -> list:
    if not os.path.isdir(FACES_DIR):
        return []
    names = []
    for n in sorted(os.listdir(FACES_DIR), key=str.lower):
        if os.path.isfile(os.path.join(FACES_DIR, n, 'reference.png')):
            names.append(n)
    return names


def load_face(name: str):
    """Return the reference image (numpy HWC uint8) of a saved face, or None."""
    if not name:
        return None
    path = os.path.join(_face_dir(name), 'reference.png')
    if not os.path.isfile(path):
        return None
    return np.array(Image.open(path).convert('RGB'))


def save_face(name: str, image) -> str:
    name = sanitize_name(name)
    if name == '':
        raise ValueError('Please enter a name for this face.')
    if image is None:
        raise ValueError('Please upload a face image first.')
    d = _face_dir(name)
    os.makedirs(d, exist_ok=True)
    img = Image.fromarray(np.asarray(image).astype(np.uint8)).convert('RGB')
    img.save(os.path.join(d, 'reference.png'))
    try:
        from extras.face_crop import crop_image
        face = crop_image(np.array(img))
        Image.fromarray(np.asarray(face).astype(np.uint8)).convert('RGB').save(os.path.join(d, 'face.png'))
    except Exception as e:
        print(f'[Face Library] Could not crop face, storing reference only: {e}')
    emb = os.path.join(d, 'embedding.pt')
    if os.path.isfile(emb):
        os.remove(emb)
    with open(os.path.join(d, 'face.json'), 'w', encoding='utf-8') as f:
        json.dump({'name': name, 'created': time.strftime('%Y-%m-%d %H:%M:%S')}, f, indent=2)
    return name


def delete_face(name: str) -> None:
    d = _face_dir(name)
    if name and os.path.isdir(d):
        shutil.rmtree(d, ignore_errors=True)


def embedding_path(name: str):
    if not name:
        return None
    return os.path.join(_face_dir(name), 'embedding.pt')
