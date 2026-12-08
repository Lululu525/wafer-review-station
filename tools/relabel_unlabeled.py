"""用已訓練好的模型，重新替「未標註」晶圓打 label（以整個 lot 為單位抽樣）。
用法：python tools/relabel_unlabeled.py <LSWMD 已轉成新版 pandas 的 pkl> <artifacts 目錄> [片數]
"""
import json, os, sys
import numpy as np
import pandas as pd
import torch, torch.nn as nn

src, art = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 30000
meta = json.load(open(os.path.join(art, "meta.json")))
CLASSES, IMG, T = meta["classes"], meta["img"], meta["temperature"]

df = pd.read_pickle(src)
lab = df["failureType"].map(lambda x: np.asarray(x, dtype=object).size > 0)
unl_all = df[~lab].copy(); del df
unl_all["lot"] = unl_all["lotName"].astype(str)
lots = unl_all["lot"].drop_duplicates().sample(frac=1, random_state=42)
cum = unl_all.groupby("lot").size().reindex(lots).cumsum()
keep = cum.index[: int((cum < N).sum()) + 1]
unl = unl_all[unl_all["lot"].isin(keep)].reset_index(drop=True); del unl_all


def resize_nn(m, s=IMG):
    m = np.asarray(m); h, w = m.shape
    return m[(np.arange(s) * h / s).astype(int)][:, (np.arange(s) * w / s).astype(int)].astype(np.uint8)


X = np.stack([resize_nn(m) for m in unl["waferMap"]])


class WaferCNN(nn.Module):
    def __init__(self, n_cls):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                            nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(2, 32), blk(32, 64), blk(64, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n_cls))
    def forward(self, x): return self.head(self.f(x))


model = WaferCNN(len(CLASSES)); model.load_state_dict(torch.load(os.path.join(art, "wafer_cnn.pt"), map_location="cpu")); model.eval()
probs = []
with torch.no_grad():
    for s in range(0, len(X), 1024):
        xb = torch.from_numpy(X[s:s + 1024])
        xb = torch.stack([(xb >= 1).float(), (xb == 2).float()], 1)
        probs.append((model(xb) / T).softmax(1).numpy())
probs = np.concatenate(probs)

u = unl[["lot", "waferIndex", "dieSize"]].copy(); u.columns = ["lot", "wafer_index", "die_size"]
u.insert(0, "wafer_id", [f"{l}-W{int(w):02d}" if pd.notna(w) else f"{l}-u{i}" for i, (l, w) in enumerate(zip(u.lot, u.wafer_index))])
u["label"] = np.nan
u["pred"] = [CLASSES[i] for i in probs.argmax(1)]
u["conf"] = probs.max(1).round(5)
for k, c in enumerate(CLASSES): u[f"p_{c}"] = probs[:, k].round(5)
u.to_csv(os.path.join(art, "unlabeled_predictions.csv"), index=False)
np.savez_compressed(os.path.join(art, "unlabeled_maps.npz"), maps=X)
print(f"{u.lot.nunique()} lots, {len(u)} wafers"); print(u["pred"].value_counts().to_string())
for tau in [0.8, 0.9, 0.95]:
    print(f"τ={tau}: 自動打 label {np.mean(u['conf'] >= tau):.1%}")
