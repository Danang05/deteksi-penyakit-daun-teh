"""Inti inferensi Ensemble Deep Learning untuk deteksi penyakit daun teh.

Dipakai bersama oleh aplikasi Streamlit (app.py) dan capsule Codeocean (evaluate.py).

Alur sama dengan notebook Skenario 2 dan 3:
  citra -> resize 256x256 -> resize 224x224 -> normalisasi ImageNet
  -> ResNet50, DenseNet121, EfficientNetB0 (softmax)
  -> Soft Voting, Hard Voting, Stacking (Logistic Regression)

Bagian ensemble hanya memakai NumPy (bisa diuji tanpa torch). torch dan torchvision
baru di-import saat kelas TeaEnsemble dibuat.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

BASE_MODELS = ["ResNet50", "DenseNet121", "EfficientNetB0"]
ENSEMBLES = ["Soft Voting", "Hard Voting", "Stacking"]
ALL_METHODS = BASE_MODELS + ENSEMBLES

IMG_CACHE = 256   # ukuran cache pada pelatihan (sumber random crop di S2/S3)
IMG_SIZE = 224    # ukuran input model
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------
# Bagian NumPy: teknik ensemble (identik dengan notebook Skenario 2 dan 3)
# ----------------------------------------------------------------------------
def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def soft_vote(P_list):
    """Rata-rata probabilitas ketiga model."""
    p = np.mean(P_list, axis=0)
    return p.argmax(1), p


def hard_vote(P_list):
    """Suara terbanyak. Jika seri, pilih kelas dengan rata-rata probabilitas tertinggi.
    Skor yang dikembalikan = proporsi suara tiap kelas."""
    N, K = P_list[0].shape
    preds = np.stack([p.argmax(1) for p in P_list], axis=1)
    votes = np.zeros((N, K))
    for m in range(preds.shape[1]):
        votes[np.arange(N), preds[:, m]] += 1
    mean_p = np.mean(P_list, axis=0)
    cand = votes == votes.max(axis=1, keepdims=True)
    final = np.where(cand, mean_p, -1.0).argmax(1)
    return final, votes / len(P_list)


def stacking_vote(P_list, coef, intercept):
    """Meta-learner Logistic Regression (multinomial). Fitur = gabungan probabilitas 3 model."""
    feats = np.concatenate(P_list, axis=1)               # (N, 3K)
    p = softmax(feats @ coef.T + intercept)              # (N, K)
    return p.argmax(1), p


def combine_methods(P, coef, intercept):
    """P: dict nama_model -> (N,K). Hasil: dict metode -> (prediksi (N,), skor (N,K))."""
    plist = [np.asarray(P[m], dtype=np.float64) for m in BASE_MODELS]
    out = {m: (np.asarray(P[m]).argmax(1), np.asarray(P[m])) for m in BASE_MODELS}
    out["Soft Voting"] = soft_vote(plist)
    out["Hard Voting"] = hard_vote(plist)
    out["Stacking"] = stacking_vote(plist, coef, intercept)
    return out


# ----------------------------------------------------------------------------
# Bagian torch: memuat model dan menjalankan inferensi
# ----------------------------------------------------------------------------
def models_ready(models_dir) -> bool:
    d = Path(models_dir)
    need = [d / "labels.json", d / "stacking_meta.npz"] + [d / f"{m}.pt" for m in BASE_MODELS]
    return all(p.exists() for p in need)


def load_image(src) -> Image.Image:
    """Buka gambar (path, file-like, atau PIL), rapikan orientasi EXIF, ubah ke RGB."""
    img = src if isinstance(src, Image.Image) else Image.open(src)
    return ImageOps.exif_transpose(img).convert("RGB")


class TeaEnsemble:
    def __init__(self, models_dir="models"):
        import torch  # import lambat, jadi hanya di sini

        self.torch = torch
        d = Path(models_dir)
        if not models_ready(d):
            raise FileNotFoundError(f"File model belum lengkap di: {d.resolve()}")
        self.info = json.loads((d / "labels.json").read_text(encoding="utf-8"))
        self.classes = list(self.info["classes"])
        z = np.load(d / "stacking_meta.npz")
        self.coef, self.intercept = z["coef"], z["intercept"]
        self.models = {m: self._load(m, d / f"{m}.pt") for m in BASE_MODELS}

    # -- model ---------------------------------------------------------------
    def _build(self, name):
        import torch.nn as nn
        from torchvision import models

        k = len(self.classes)
        if name == "ResNet50":
            m = models.resnet50(weights=None)
            m.fc = nn.Linear(m.fc.in_features, k)
        elif name == "DenseNet121":
            m = models.densenet121(weights=None)
            m.classifier = nn.Linear(m.classifier.in_features, k)
        elif name == "EfficientNetB0":
            m = models.efficientnet_b0(weights=None)
            m.classifier[1] = nn.Linear(m.classifier[1].in_features, k)
        else:
            raise ValueError(name)
        return m

    def _load(self, name, path):
        torch = self.torch
        sd = torch.load(path, map_location="cpu", weights_only=True)
        sd = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}  # fp16 -> fp32
        m = self._build(name)
        m.load_state_dict(sd)
        return m.eval()

    # -- praproses: sama dengan pipeline cache + Resize S2/S3 --------------------
    def preprocess(self, img: Image.Image):
        torch = self.torch
        from torchvision.transforms import v2

        img = img.convert("RGB").resize((IMG_CACHE, IMG_CACHE), Image.BILINEAR)
        t = torch.from_numpy(np.array(img, dtype=np.uint8)).permute(2, 0, 1).contiguous()
        t = v2.Resize((IMG_SIZE, IMG_SIZE), antialias=True)(t)         # uint8
        x = t.float().div_(255.0)
        mean = torch.tensor(MEAN).view(3, 1, 1)
        std = torch.tensor(STD).view(3, 1, 1)
        return (x - mean) / std

    # -- inferensi -----------------------------------------------------------------
    def base_probs(self, imgs, batch_size=16):
        """imgs: list PIL. Hasil: dict nama_model -> array (N,K) probabilitas softmax."""
        torch = self.torch
        outs = {m: [] for m in BASE_MODELS}
        with torch.inference_mode():
            for i in range(0, len(imgs), batch_size):
                x = torch.stack([self.preprocess(im) for im in imgs[i:i + batch_size]])
                for name, model in self.models.items():
                    outs[name].append(torch.softmax(model(x), dim=1).numpy())
        return {m: np.concatenate(v, axis=0) for m, v in outs.items()}

    def predict_many(self, imgs, batch_size=16):
        """Hasil: dict metode -> (prediksi (N,), skor (N,K))."""
        return combine_methods(self.base_probs(imgs, batch_size), self.coef, self.intercept)

    def predict(self, img: Image.Image):
        """Satu gambar. Hasil: dict metode -> dict(pred, label, score, proba)."""
        res = self.predict_many([img])
        out = {}
        for method, (pred, score) in res.items():
            k = int(pred[0])
            out[method] = dict(pred=k, label=self.classes[k], score=float(score[0, k]),
                               proba=score[0].astype(float))
        return out
