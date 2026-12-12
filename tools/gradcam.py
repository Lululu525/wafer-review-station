"""Grad-CAM：模型最後是「全域平均池化＋全連接層」，所以 Grad-CAM 等於 CAM：
熱力圖 = ReLU(Σ_k w[類別,k] × 第 k 張 8×8 特徵圖)，再放大到 64×64。用 ONNX 模型即可計算，不需要 PyTorch。"""
import numpy as np
from PIL import Image
def cam_from(feat, W, k, size=64):
    c = np.maximum(np.tensordot(W[k], feat, 1), 0)
    c = np.asarray(Image.fromarray((c / (c.max() + 1e-9) * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)) / 255.0
    return c
