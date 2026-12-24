"""Revive: Facebook-tags-style face detection and recognition (runs on CPU).

Detection reuses the RetinaFace model that ships with Fooocus for FaceSwap face cropping
(facexlib, models/controlnet/detection_Resnet50_Final.pth). The repo has no face-recognition
model, so identity matching uses OpenCV's SFace model (Apache-2.0, ~37 MB, downloaded once on
first use into models/face_recognition/). Everything runs on CPU so it never competes with
generation for VRAM.
"""
import os
import threading

import cv2
import numpy as np

import modules.config
from modules import face_library

SFACE_FILENAME = 'face_recognition_sface_2021dec.onnx'
SFACE_URL = ('https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/'
             'face_recognition_sface/' + SFACE_FILENAME)
SFACE_DIR = os.path.join(os.path.dirname(modules.config.path_controlnet.rstrip('/\\')) if
                         isinstance(modules.config.path_controlnet, str) else 'models', 'face_recognition')

# SFace cosine similarity: OpenCV recommends 0.363 for "same person".
MATCH_THRESHOLD = 0.363

# Standard ArcFace 5-point template for 112x112 crops (same as SFace uses).
_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                      [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)

_lock = threading.Lock()
_helper = None
_recognizer = None
_recognizer_failed = False


def _get_helper():
    global _helper
    if _helper is None:
        from extras.facexlib.utils.face_restoration_helper import FaceRestoreHelper
        _helper = FaceRestoreHelper(upscale_factor=1, model_rootpath=modules.config.path_controlnet, device='cpu')
    return _helper


def _get_recognizer():
    global _recognizer, _recognizer_failed
    if _recognizer is not None or _recognizer_failed:
        return _recognizer
    path = os.path.join(SFACE_DIR, SFACE_FILENAME)
    if not os.path.isfile(path):
        try:
            from modules.model_loader import load_file_from_url
            load_file_from_url(url=SFACE_URL, model_dir=SFACE_DIR, file_name=SFACE_FILENAME)
        except Exception as e:
            print(f'[Face Tags] Could not download SFace model: {e}')
    if not os.path.isfile(path):
        _recognizer_failed = True
        return None
    try:
        _recognizer = cv2.FaceRecognizerSF.create(path, '', cv2.dnn.DNN_BACKEND_OPENCV, cv2.dnn.DNN_TARGET_CPU)
    except Exception as e:
        print(f'[Face Tags] Could not load SFace model: {e}')
        _recognizer_failed = True
    return _recognizer


def detect_faces(img_rgb: np.ndarray, max_side: int = 1280):
    """Return list of dicts: box (x1,y1,x2,y2 in original pixels), landmarks (5x2), crop (RGB), embedding."""
    if img_rgb is None:
        return []
    img_rgb = np.asarray(img_rgb)
    if img_rgb.ndim == 2:
        img_rgb = np.stack([img_rgb] * 3, axis=-1)
    img_rgb = img_rgb[:, :, :3].astype(np.uint8)
    h, w = img_rgb.shape[:2]
    scale = 1.0
    work = img_rgb
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        work = cv2.resize(img_rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    bgr = np.ascontiguousarray(work[:, :, ::-1])

    with _lock:
        helper = _get_helper()
        helper.clean_all()
        helper.read_image(bgr)
        helper.get_face_landmarks_5()
        boxes = [list(map(float, b[:4])) for b in helper.det_faces]
        landmarks = [np.asarray(l, dtype=np.float32) for l in helper.all_landmarks_5]

    rec = _get_recognizer()
    faces = []
    for box, lm in zip(boxes, landmarks):
        x1, y1, x2, y2 = [v / scale for v in box]
        lm_orig = lm / scale
        # padded crop of the face from the original image (used as reference when saving)
        bw, bh = x2 - x1, y2 - y1
        cx1, cy1 = int(max(0, x1 - 0.35 * bw)), int(max(0, y1 - 0.45 * bh))
        cx2, cy2 = int(min(w, x2 + 0.35 * bw)), int(min(h, y2 + 0.25 * bh))
        crop = img_rgb[cy1:cy2, cx1:cx2].copy()
        emb = None
        if rec is not None and crop.size > 0:
            M, _ = cv2.estimateAffinePartial2D(lm_orig.astype(np.float32), _TEMPLATE, method=cv2.LMEDS)
            if M is not None:
                aligned = cv2.warpAffine(np.ascontiguousarray(img_rgb[:, :, ::-1]), M, (112, 112))
                e = rec.feature(aligned).flatten().astype(np.float32)
                n = float(np.linalg.norm(e))
                emb = e / n if n > 0 else e
        faces.append({'box': (x1, y1, x2, y2), 'crop': crop, 'embedding': emb})
    # left-to-right order, nicer for tagging
    faces.sort(key=lambda f: f['box'][0])
    return faces


def library_embeddings():
    """Compute (and cache) SFace embeddings for every saved face. Returns {name: embedding}."""
    result = {}
    for name in face_library.list_faces():
        d = os.path.join(face_library.FACES_DIR, name)
        cache = os.path.join(d, 'sface.npy')
        if os.path.isfile(cache):
            try:
                result[name] = np.load(cache)
                continue
            except Exception:
                pass
        img = face_library.load_face(name)
        if img is None:
            continue
        faces = detect_faces(img)
        faces = [f for f in faces if f['embedding'] is not None]
        if not faces:
            continue
        best = max(faces, key=lambda f: (f['box'][2] - f['box'][0]) * (f['box'][3] - f['box'][1]))
        result[name] = best['embedding']
        try:
            np.save(cache, best['embedding'])
        except Exception:
            pass
    return result


def match(embedding, library=None, threshold: float = MATCH_THRESHOLD):
    """Return (name, score) of best saved face above threshold, else (None, best_score)."""
    if embedding is None:
        return None, 0.0
    library = library_embeddings() if library is None else library
    best_name, best_score = None, -1.0
    for name, e in library.items():
        s = float(np.dot(embedding, e))
        if s > best_score:
            best_name, best_score = name, s
    if best_name is not None and best_score >= threshold:
        return best_name, best_score
    return None, max(best_score, 0.0)


_PALETTE = [(255, 106, 61), (61, 170, 255), (90, 220, 120), (240, 200, 60), (200, 100, 240), (255, 90, 150)]


def draw_tags(img_rgb: np.ndarray, faces: list, labels: list):
    img = np.ascontiguousarray(np.asarray(img_rgb)[:, :, :3].astype(np.uint8).copy())
    h, w = img.shape[:2]
    thick = max(2, int(round(max(h, w) / 400)))
    font_scale = max(0.5, max(h, w) / 1200)
    for i, f in enumerate(faces):
        color = _PALETTE[i % len(_PALETTE)]
        x1, y1, x2, y2 = [int(round(v)) for v in f['box']]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
        label = f"{i + 1}. {labels[i]}" if i < len(labels) else str(i + 1)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
        ty = y1 - 6 if y1 - th - 10 > 0 else y2 + th + 8
        cv2.rectangle(img, (x1, ty - th - 6), (x1 + tw + 8, ty + 4), color, -1)
        cv2.putText(img, label, (x1 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thick, cv2.LINE_AA)
    return img
