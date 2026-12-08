"""產生 01_train_wm811k.ipynb。改 notebook 內容就改這支，然後重跑：python tools/build_notebook.py"""
import json, os

CELLS = []
def md(s): CELLS.append(("markdown", s.strip("\n")))
def code(s): CELLS.append(("code", s.strip("\n")))

md(r"""
# 晶圓缺陷 AI 初判模型訓練（WM-811K）

這本 notebook 會產出工作站（`app.py`）需要的三個檔案，打包成 `artifacts.zip`：

| 檔案 | 內容 |
|---|---|
| `predictions.csv` | 測試集每片晶圓的真實標籤、模型預測、校正後信心、各類別機率 |
| `maps.npz` | 測試集晶圓圖（64×64，0=晶圓外、1=良品 die、2=不良 die），給複判畫面顯示 |
| `meta.json` | 類別清單、溫度校正參數、整體指標 |

**使用方式**：Colab →「執行階段」→「變更執行階段類型」選 **T4 GPU** →「全部執行」。
跑完會自動下載 `artifacts.zip`，解壓到專案的 `artifacts/` 資料夾即可。

> 為了貼近產線：資料是 **依 lot（批號）切分**，測試集的 lot 完全沒在訓練時看過，等同「新批次進線」。
> 測試集也保留真實比例（大部分是 none），模擬每天真實的進料組成。
""")

code(r"""
# 只有 Colab 需要；本機已安裝可略過
!pip -q install kagglehub
""")

code(r"""
import os
# ===== 參數 =====
IMG        = int(os.environ.get("WAFER_IMG", 64))  # 統一縮放尺寸
EPOCHS     = int(os.environ.get("WAFER_EPOCHS", 15))
BATCH      = 256
LR         = 1e-3
NONE_CAP   = int(os.environ.get("WAFER_NONE_CAP", 30000))  # 每個 epoch 最多抽多少張 none（避免被 none 淹沒、也加快訓練）
SEED       = 42
DATA_PATH  = os.environ.get("WAFER_DATA")   # 已有 LSWMD.pkl 就填路徑；None 則自動從 Kaggle 下載
OUT_DIR    = os.environ.get("WAFER_OUT", "artifacts")
UNL_N      = int(os.environ.get("WAFER_UNL_N", 30000))  # 抽多少張「未標註」晶圓，模擬每天新進線、沒人看過的晶圓
os.makedirs(OUT_DIR, exist_ok=True)
""")

md(r"""
## 1. 取得資料
自動用 `kagglehub` 下載。若失敗（例如要求登入），改用手動：到 Kaggle 下載 `LSWMD.pkl`，上傳到 Google Drive，然後：
```python
from google.colab import drive; drive.mount('/content/drive')
DATA_PATH = '/content/drive/MyDrive/LSWMD.pkl'
```
""")

code(r"""
import glob
if DATA_PATH is None:
    import kagglehub
    d = kagglehub.dataset_download("qingyi/wm811k-wafer-map")
    cands = glob.glob(os.path.join(d, "**", "*.pkl"), recursive=True)
    assert cands, f"下載資料夾裡找不到 .pkl：{d}"
    DATA_PATH = cands[0]
print("DATA_PATH =", DATA_PATH, f"({os.path.getsize(DATA_PATH)/1e9:.2f} GB)")
""")

md(r"""
## 2. 讀取舊版 pickle
`LSWMD.pkl` 是用很舊的 pandas 存的，新版 pandas 直接讀會出現 `No module named 'pandas.indexes'`。
這裡用自訂的 unpickler：(1) 把舊模組路徑對應到新版；(2) **只允許 numpy / pandas 物件**，
避免下載來的 pickle 執行任意程式碼（pickle 本身有這個風險）。實測讀完整份 81 萬張只要幾秒。
""")

code(r"""
import sys, pickle, gc
import numpy as np
import pandas as pd

class SafeLegacyUnpickler(pickle.Unpickler):
    OK_BUILTINS = {"object", "slice", "range", "complex", "frozenset", "set", "list", "dict", "tuple", "bytearray"}
    def find_class(self, module, name):
        module = {"copy_reg": "copyreg", "__builtin__": "builtins"}.get(module, module)
        if module == "builtins" and name in self.OK_BUILTINS or (module, name) == ("copyreg", "_reconstructor"):
            return super().find_class(module, name)
        if not module.startswith(("numpy", "pandas")):
            raise pickle.UnpicklingError(f"不允許的物件：{module}.{name}")
        module = module.replace("pandas.indexes", "pandas.core.indexes")
        if name in ("Int64Index", "UInt64Index", "Float64Index"):
            return pd.Index
        return super().find_class(module, name)

with open(DATA_PATH, "rb") as f:
    df = SafeLegacyUnpickler(f, encoding="latin1").load()
print(df.shape); print(df.columns.tolist())
""")

md(r"""
## 3. 整理標籤
`failureType` 是巢狀陣列（例如 `[['Center']]`），沒標註的是空陣列。只留有標註的晶圓。
""")

code(r"""
def first_str(x):
    a = np.asarray(x, dtype=object).ravel()
    return str(a[0]) if a.size else None

df["label"] = df["failureType"].map(first_str)
df["lot"]   = df["lotName"].astype(str)
lab = df[df["label"].notna()][["waferMap", "lot", "waferIndex", "dieSize", "label"]].reset_index(drop=True)
unl_all = df[df["label"].isna()]
# 以「整個 lot」為單位抽樣，跟產線一批一批進來一樣
_lots = unl_all["lot"].drop_duplicates().sample(frac=1, random_state=SEED)
_cum = unl_all.groupby("lot").size().reindex(_lots).cumsum()
_keep = _cum.index[: int((_cum < UNL_N).sum()) + 1]
unl = unl_all[unl_all["lot"].isin(_keep)][["waferMap", "lot", "waferIndex", "dieSize"]].reset_index(drop=True)
print(f"未標註：{len(unl_all):,} 片（抽 {unl.lot.nunique():,} 個 lot、{len(unl):,} 片當作新進線晶圓）")
del df, unl_all; gc.collect()

CLASSES = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]
lab = lab[lab["label"].isin(CLASSES)].reset_index(drop=True)
print(f"有標註：{len(lab):,} 片，lot 數：{lab['lot'].nunique():,}")
print(lab["label"].value_counts().to_string())
""")

md("## 4. 縮放成 64×64（最近鄰，保留 0/1/2 三種值）")

code(r"""
def resize_nn(m, s=IMG):
    m = np.asarray(m)
    h, w = m.shape
    ri = (np.arange(s) * h / s).astype(int)
    ci = (np.arange(s) * w / s).astype(int)
    return m[ri][:, ci].astype(np.uint8)

X = np.empty((len(lab), IMG, IMG), np.uint8)
for i, m in enumerate(lab["waferMap"]):
    X[i] = resize_nn(m)
    if i % 50000 == 0: print(f"{i:,}/{len(lab):,}")
y = lab["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
lab = lab.drop(columns=["waferMap"]); gc.collect()
print(X.shape, np.bincount(y, minlength=len(CLASSES)))
""")

md(r"""
## 5. 依 lot 切分：訓練 70% / 驗證 10% / 測試 20%
同一個 lot 的晶圓只會出現在其中一組，避免「考古題」效應。
""")

code(r"""
from sklearn.model_selection import GroupShuffleSplit
groups = lab["lot"].to_numpy()
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
trval_idx, test_idx = next(gss.split(X, y, groups))
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=SEED)
tr_rel, va_rel = next(gss2.split(trval_idx, y[trval_idx], groups[trval_idx]))
train_idx, val_idx = trval_idx[tr_rel], trval_idx[va_rel]
assert not (set(groups[train_idx]) & set(groups[test_idx]))
for n, ix in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
    print(f"{n:5s} {len(ix):7,} 片  {len(set(groups[ix])):5,} lots  缺陷比例 {np.mean(y[ix] != 0):.1%}")
""")

md(r"""
## 6. 模型與訓練
- 輸入 2 個通道：「是不是晶圓上的 die」、「是不是不良 die」
- 小型 CNN（3 層卷積），訓練快、夠用就好
- 資料增強：隨機旋轉 90° 與翻轉（缺陷圖樣跟晶圓擺放方向無關）
- 類別不平衡：每個 epoch 只抽部分 none ＋ 依類別頻率加權的 loss
- 以驗證集 macro-F1 挑最佳 epoch
""")

code(r"""
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import f1_score
torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev)

def to_tensor(xb):
    xb = torch.from_numpy(xb).to(dev)
    return torch.stack([(xb >= 1).float(), (xb == 2).float()], 1)

class WaferCNN(nn.Module):
    def __init__(self, n_cls):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                            nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(2, 32), blk(32, 64), blk(64, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n_cls))
    def forward(self, x): return self.head(self.f(x))

model = WaferCNN(len(CLASSES)).to(dev)
none_tr = train_idx[y[train_idx] == 0]; defect_tr = train_idx[y[train_idx] != 0]
cnt = np.bincount(y[defect_tr], minlength=len(CLASSES)).astype(float); cnt[0] = min(NONE_CAP, len(none_tr))
w = 1 / np.sqrt(np.maximum(cnt, 1)); w = w / w.mean()
crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=dev))
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * int(np.ceil((len(defect_tr) + cnt[0]) / BATCH)))
use_amp = dev == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

@torch.no_grad()
def predict_logits(idx, bs=1024):
    model.eval(); out = []
    for s in range(0, len(idx), bs):
        with torch.autocast(dev, enabled=use_amp):
            out.append(model(to_tensor(X[idx[s:s+bs]])).float().cpu())
    return torch.cat(out)

best_f1, best_state = -1, None
for ep in range(EPOCHS):
    model.train()
    ep_idx = np.concatenate([defect_tr, rng.choice(none_tr, int(cnt[0]), replace=False)]); rng.shuffle(ep_idx)
    tot = 0.0
    for s in range(0, len(ep_idx), BATCH):
        b = ep_idx[s:s+BATCH]
        xb = to_tensor(X[b]); yb = torch.from_numpy(y[b]).to(dev)
        xb = torch.rot90(xb, int(rng.integers(4)), dims=(2, 3))
        if rng.random() < 0.5: xb = torch.flip(xb, dims=(3,))
        with torch.autocast(dev, enabled=use_amp):
            loss = crit(model(xb), yb)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        tot += loss.item() * len(b)
    vp = predict_logits(val_idx).argmax(1).numpy()
    f1 = f1_score(y[val_idx], vp, average="macro", labels=range(len(CLASSES)), zero_division=0)
    acc = (vp == y[val_idx]).mean()
    print(f"epoch {ep+1:2d}  loss {tot/len(ep_idx):.4f}  val acc {acc:.4f}  val macro-F1 {f1:.4f}")
    if f1 > best_f1:
        best_f1 = f1; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
model.load_state_dict(best_state)
print("best val macro-F1:", round(best_f1, 4))
""")

md(r"""
## 7. 信心校正（Temperature Scaling）
模型給的機率常常「過度自信」。用驗證集找一個溫度 T，讓「信心 0.9」真的大約對 90%，
這樣工作站裡的門檻才有實際意義。
""")

code(r"""
val_logits = predict_logits(val_idx); val_y = torch.from_numpy(y[val_idx])
logT = torch.zeros(1, requires_grad=True)
lbfgs = torch.optim.LBFGS([logT], lr=0.1, max_iter=100)
def _closure():
    lbfgs.zero_grad(); l = F.cross_entropy(val_logits / logT.exp(), val_y); l.backward(); return l
lbfgs.step(_closure)
T = float(logT.detach().exp())

def ece(probs, labels, n_bins=15):
    conf, pred = probs.max(1); acc = (pred == labels).float(); e = 0.0
    edges = torch.linspace(0, 1, n_bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.float().mean() * (acc[m].mean() - conf[m].mean()).abs()
    return float(e)
print(f"T = {T:.3f}   ECE 校正前 {ece(val_logits.softmax(1), val_y):.4f} → 校正後 {ece((val_logits/T).softmax(1), val_y):.4f}")
""")

md("## 8. 測試集表現（模擬新批次）")

code(r"""
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
test_probs = (predict_logits(test_idx) / T).softmax(1).numpy()
pred = test_probs.argmax(1); conf = test_probs.max(1); yt = y[test_idx]
print(classification_report(yt, pred, labels=range(len(CLASSES)), target_names=CLASSES, digits=3, zero_division=0))

cm = confusion_matrix(yt, pred, labels=range(len(CLASSES)), normalize="true")
fig, ax = plt.subplots(figsize=(7, 6)); im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right"); ax.set_yticks(range(len(CLASSES)), CLASSES)
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        ax.text(j, i, f"{cm[i,j]:.2f}", ha="center", va="center", fontsize=7, color="white" if cm[i,j] > .5 else "black")
ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Confusion matrix (row-normalized)")
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"), dpi=150); plt.show()

print("\n門檻 τ | 自動處理比例 | 自動處理部分錯判率")
for tau in [0.5, 0.7, 0.8, 0.9, 0.95, 0.99]:
    a = conf >= tau
    print(f"{tau:5.2f} | {a.mean():8.1%}   | {(pred[a] != yt[a]).mean() if a.any() else 0:.2%}")
""")

md("## 9. 匯出給工作站用的檔案")

code(r"""
import json, shutil
out = lab.iloc[test_idx][["lot", "waferIndex", "dieSize"]].reset_index(drop=True)
out.columns = ["lot", "wafer_index", "die_size"]
out.insert(0, "wafer_id", [f"{l}-W{int(w):02d}" if pd.notna(w) else f"{l}-{i}" for i, (l, w) in enumerate(zip(out.lot, out.wafer_index))])
out["label"] = [CLASSES[i] for i in yt]
out["pred"]  = [CLASSES[i] for i in pred]
out["conf"]  = conf.round(5)
for k, c in enumerate(CLASSES): out[f"p_{c}"] = test_probs[:, k].round(5)
out.to_csv(os.path.join(OUT_DIR, "predictions.csv"), index=False)
np.savez_compressed(os.path.join(OUT_DIR, "maps.npz"), maps=X[test_idx])
meta = dict(classes=CLASSES, temperature=T, img=IMG, n_test=int(len(test_idx)),
            test_accuracy=float((pred == yt).mean()),
            test_macro_f1=float(f1_score(yt, pred, average="macro", labels=range(len(CLASSES)), zero_division=0)),
            val_macro_f1=float(best_f1), source=os.path.basename(DATA_PATH))
json.dump(meta, open(os.path.join(OUT_DIR, "meta.json"), "w"), indent=2)
torch.save(model.state_dict(), os.path.join(OUT_DIR, "wafer_cnn.pt"))
print(json.dumps(meta, indent=2)); print(os.listdir(OUT_DIR))
""")

md(r"""
## 10. 幫「未標註」晶圓自動打 label
WM-811K 有約 64 萬張晶圓沒有標註，就像產線上每天新進來、還沒人看過的晶圓。
用訓練好的模型幫它們打 label：信心高的直接標，信心低的送進工作站給人確認。
""")

code(r"""
XU = np.stack([resize_nn(m) for m in unl["waferMap"]]) if len(unl) else np.zeros((0, IMG, IMG), np.uint8)
X_backup = X; X = XU                       # predict_logits 讀的是全域變數 X
unl_probs = (predict_logits(np.arange(len(XU))) / T).softmax(1).numpy() if len(XU) else np.zeros((0, len(CLASSES)))
X = X_backup
u = unl[["lot", "waferIndex", "dieSize"]].copy(); u.columns = ["lot", "wafer_index", "die_size"]
u.insert(0, "wafer_id", [f"{l}-W{int(w):02d}" if pd.notna(w) else f"{l}-u{i}" for i, (l, w) in enumerate(zip(u.lot, u.wafer_index))])
u["label"] = np.nan
u["pred"] = [CLASSES[i] for i in unl_probs.argmax(1)]
u["conf"] = unl_probs.max(1).round(5)
for k, c in enumerate(CLASSES): u[f"p_{c}"] = unl_probs[:, k].round(5)
u.to_csv(os.path.join(OUT_DIR, "unlabeled_predictions.csv"), index=False)
np.savez_compressed(os.path.join(OUT_DIR, "unlabeled_maps.npz"), maps=XU)
print("未標註晶圓的模型判定分布：\n", u["pred"].value_counts().to_string())
for tau in [0.8, 0.9, 0.95]:
    print(f"τ={tau}: 自動打 label {np.mean(u['conf'] >= tau):.1%}，需人工確認 {np.mean(u['conf'] < tau):.1%}")
shutil.make_archive("artifacts", "zip", OUT_DIR)
try:
    from google.colab import files; files.download("artifacts.zip")
except ImportError:
    pass
""")

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "accelerator": "GPU", "colab": {"provenance": []}},
      "cells": []}
for i, (t, s) in enumerate(CELLS):
    c = {"cell_type": t, "metadata": {}, "source": s.splitlines(keepends=True), "id": f"c{i:02d}"}
    if t == "code": c.update(outputs=[], execution_count=None)
    nb["cells"].append(c)

here = os.path.dirname(os.path.abspath(__file__))
path = os.path.join(here, "..", "01_train_wm811k.ipynb")
json.dump(nb, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("wrote", os.path.normpath(path))
