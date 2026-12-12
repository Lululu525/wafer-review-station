"""模型比較與消融實驗（在有 GPU 的電腦上執行，約 30～40 分鐘）

用和正式模型完全相同的 lot 切分（artifacts/lot_split.csv），比較：
  - Random Forest（傳統機器學習，16×16 降採樣特徵）
  - 基礎 CNN → ＋none 抽樣 → ＋類別加權 → ＋資料增強（＝正式版做法）
  - 正式版＋Focal Loss、正式版訓練 30 輪
每個 CNN 都用驗證集 macro-F1 挑最好的一輪，最後只在測試集評估一次。
結果寫到 results/experiments.json（含每一輪的學習曲線、混淆矩陣、推論速度）。

用法：python tools/experiments.py  [環境變數 WAFER_DATA=LSWMD.pkl 路徑；EXP_QUICK=1 只做快速測試]
"""
import os, sys, time, json, gc
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
QUICK = os.environ.get("EXP_QUICK") == "1"
OUT = os.environ.get("EXP_OUT", os.path.join(ROOT, "results"))
os.makedirs(OUT, exist_ok=True)
CLASSES = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]
SEED, IMG, BATCH, LR, NONE_CAP = 42, 64, 256, 1e-3, 30000
log = open(os.path.join(OUT, "experiments_log.txt"), "a", encoding="utf-8")
def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()

# ---------------- 1. 讀資料（和正式訓練相同的前處理） ----------------
t0 = time.time()
pkl = os.environ.get("WAFER_DATA") or os.path.join(ROOT, "data", "LSWMD.pkl")
if pkl.endswith("LSWMD.pkl"):
    from safe_load import load as safe_load
    raw = safe_load(pkl)
    def first_str(x):
        a = np.asarray(x, dtype=object).ravel()
        return str(a[0]) if a.size else None
    raw = pd.DataFrame({"waferMap": raw["waferMap"].to_numpy(), "lot": raw["lotName"].astype(str).to_numpy(),
                        "label": raw["failureType"].map(first_str).to_numpy()})
else:                                   # 已整理過的 DataFrame（測試用）
    raw = pd.read_pickle(pkl)
lab = raw[raw["label"].isin(CLASSES)].reset_index(drop=True); del raw; gc.collect()

def resize_nn(m, s=IMG):
    m = np.asarray(m); h, w = m.shape
    return m[(np.arange(s) * h / s).astype(int)][:, (np.arange(s) * w / s).astype(int)].astype(np.uint8)

X = np.stack([resize_nn(m) for m in lab["waferMap"]])
y = lab["label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
split = lab["lot"].map(pd.read_csv(os.path.join(ROOT, "artifacts", "lot_split.csv")).set_index("lot")["split"]).to_numpy()
train_idx, val_idx, test_idx = [np.flatnonzero(split == s) for s in ("train", "val", "test")]
say(f"資料讀取完成 {time.time()-t0:.0f}s：train {len(train_idx):,}／val {len(val_idx):,}／test {len(test_idx):,}")
del lab; gc.collect()

from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix
def metrics(yt, yp):
    p, r, f, _ = precision_recall_fscore_support(yt, yp, labels=range(len(CLASSES)), zero_division=0)
    defect = yt != 0
    return {"accuracy": float((yt == yp).mean()), "macro_precision": float(p.mean()), "macro_recall": float(r.mean()),
            "macro_f1": float(f.mean()), "miss_rate": float((yp[defect] == 0).mean()),        # 有缺陷卻判成 none
            "overkill_rate": float((yp[~defect] != 0).mean()),                               # none 卻判成缺陷
            "per_class_f1": {c: float(v) for c, v in zip(CLASSES, f)},
            "confusion": confusion_matrix(yt, yp, labels=range(len(CLASSES))).tolist()}

results = {"split": {"train": int(len(train_idx)), "val": int(len(val_idx)), "test": int(len(test_idx))}, "runs": {}}
res_path = os.path.join(OUT, "experiments.json")
def save(): json.dump(results, open(res_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# ---------------- 2. Random Forest ----------------
from sklearn.ensemble import RandomForestClassifier
def feats(idx, bs=20000):
    out = []
    for s in range(0, len(idx), bs):
        x = X[idx[s:s+bs]]
        die = (x >= 1).reshape(len(x), 16, 4, 16, 4).mean((2, 4)); bad = (x == 2).reshape(len(x), 16, 4, 16, 4).mean((2, 4))
        out.append(np.concatenate([die.reshape(len(x), -1), bad.reshape(len(x), -1)], 1).astype(np.float32))
    return np.concatenate(out)
rng = np.random.default_rng(SEED)
none_tr = train_idx[y[train_idx] == 0]; defect_tr = train_idx[y[train_idx] != 0]
rf_idx = np.concatenate([defect_tr, rng.choice(none_tr, min(NONE_CAP, len(none_tr)), replace=False)])
if QUICK: rf_idx = rng.choice(rf_idx, 3000, replace=False)
t1 = time.time()
rf = RandomForestClassifier(n_estimators=50 if QUICK else 300, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)
rf.fit(feats(rf_idx), y[rf_idx]); fit_s = time.time() - t1
Fte = feats(test_idx); t2 = time.time(); rf_pred = rf.predict(Fte); pred_s = time.time() - t2
one = Fte[:1]; t3 = time.perf_counter()
for _ in range(50): rf.predict(one)
rf_lat = (time.perf_counter() - t3) / 50 * 1000
results["runs"]["rf"] = {"name": "Random Forest（16×16 特徵）", "test": metrics(y[test_idx], rf_pred),
                         "train_seconds": fit_s, "ms_per_wafer_batch": pred_s / len(test_idx) * 1000, "ms_single_cpu": rf_lat}
say("RF", json.dumps({k: round(v, 4) for k, v in results["runs"]["rf"]["test"].items() if isinstance(v, float)}), f"fit {fit_s:.0f}s")
save(); del rf, Fte; gc.collect()

# ---------------- 3. CNN 系列 ----------------
import torch, torch.nn as nn, torch.nn.functional as F
dev = "cuda" if torch.cuda.is_available() else "cpu"
say("device:", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")
use_amp = dev == "cuda"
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

class FocalLoss(nn.Module):
    def __init__(self, weight, gamma=2.0):
        super().__init__(); self.w, self.g = weight, gamma
    def forward(self, logits, t):
        logp = F.log_softmax(logits.float(), 1); lp = logp.gather(1, t[:, None])[:, 0]
        return (-(self.w[t]) * (1 - lp.exp()) ** self.g * lp).sum() / self.w[t].sum()

CONFIGS = [
    ("cnn_base",   "基礎 CNN（自然分布、不加權、不增強）", dict(sample="natural", weights=False, aug=False, loss="ce", epochs=15)),
    ("cnn_sample", "＋none 抽樣",                          dict(sample="cap",     weights=False, aug=False, loss="ce", epochs=15)),
    ("cnn_weight", "＋類別加權",                            dict(sample="cap",     weights=True,  aug=False, loss="ce", epochs=15)),
    ("cnn_full",   "＋資料增強（＝正式版做法）",             dict(sample="cap",     weights=True,  aug=True,  loss="ce", epochs=15)),
    ("cnn_focal",  "正式版＋Focal Loss",                    dict(sample="cap",     weights=True,  aug=True,  loss="focal", epochs=15)),
    ("cnn_30ep",   "正式版，訓練 30 輪",                    dict(sample="cap",     weights=True,  aug=True,  loss="ce", epochs=30)),
]
only = os.environ.get("EXP_ONLY")
for key, name, cfg in CONFIGS:
    if only and key not in only.split(","): continue
    torch.manual_seed(SEED); rng = np.random.default_rng(SEED)
    model = WaferCNN(len(CLASSES)).to(dev)
    epochs = 1 if QUICK else cfg["epochs"]
    n_ep = len(defect_tr) + min(NONE_CAP, len(none_tr))           # 每輪片數固定 47,697，各設定一樣
    if QUICK: n_ep = 2000
    cnt = np.bincount(y[defect_tr], minlength=len(CLASSES)).astype(float); cnt[0] = min(NONE_CAP, len(none_tr))
    w = 1 / np.sqrt(np.maximum(cnt, 1)); w = w / w.mean()
    wt = torch.tensor(w if cfg["weights"] else np.ones(len(CLASSES)), dtype=torch.float32, device=dev)
    crit = FocalLoss(wt) if cfg["loss"] == "focal" else nn.CrossEntropyLoss(weight=wt)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=epochs * int(np.ceil(n_ep / BATCH)))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    @torch.no_grad()
    def predict(idx, bs=1024):
        model.eval(); out = []
        for s in range(0, len(idx), bs):
            with torch.autocast(dev, enabled=use_amp):
                out.append(model(to_tensor(X[idx[s:s+bs]])).float().cpu())
        return torch.cat(out)
    curve, best_f1, best_state, best_ep = [], -1, None, 0
    t1 = time.time()
    for ep in range(epochs):
        model.train()
        if cfg["sample"] == "natural": ep_idx = rng.choice(train_idx, n_ep, replace=False)
        else: ep_idx = np.concatenate([defect_tr, rng.choice(none_tr, int(cnt[0]), replace=False)])
        if QUICK: ep_idx = rng.choice(ep_idx, n_ep, replace=False)
        rng.shuffle(ep_idx); tot = 0.0
        for s in range(0, len(ep_idx), BATCH):
            b = ep_idx[s:s+BATCH]; xb = to_tensor(X[b]); yb = torch.from_numpy(y[b]).to(dev)
            if cfg["aug"]:
                xb = torch.rot90(xb, int(rng.integers(4)), dims=(2, 3))
                if rng.random() < 0.5: xb = torch.flip(xb, dims=(3,))
            with torch.autocast(dev, enabled=use_amp):
                loss = crit(model(xb), yb)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(b)
        vp = predict(val_idx).argmax(1).numpy()
        f1 = f1_score(y[val_idx], vp, average="macro", labels=range(len(CLASSES)), zero_division=0)
        curve.append({"epoch": ep + 1, "loss": tot / len(ep_idx), "val_acc": float((vp == y[val_idx]).mean()), "val_f1": float(f1)})
        say(f"[{key}] epoch {ep+1:2d} loss {tot/len(ep_idx):.4f} val acc {curve[-1]['val_acc']:.4f} val F1 {f1:.4f}")
        if f1 > best_f1: best_f1, best_ep, best_state = f1, ep + 1, {k: v.detach().clone() for k, v in model.state_dict().items()}
    train_s = time.time() - t1
    model.load_state_dict(best_state)
    tp = predict(test_idx).argmax(1).numpy()
    # 推論速度：GPU 批次，以及 CPU 單片（產線上一片一片進來的情況）
    t2 = time.time(); predict(test_idx); gpu_ms = (time.time() - t2) / len(test_idx) * 1000
    cpu = WaferCNN(len(CLASSES)); cpu.load_state_dict({k: v.cpu() for k, v in best_state.items()}); cpu.eval()
    x1 = torch.stack([(torch.from_numpy(X[test_idx[:1]]) >= 1).float(), (torch.from_numpy(X[test_idx[:1]]) == 2).float()], 1)
    with torch.no_grad():
        for _ in range(5): cpu(x1)
        t3 = time.perf_counter()
        for _ in range(100): cpu(x1)
    cpu_ms = (time.perf_counter() - t3) / 100 * 1000
    results["runs"][key] = {"name": name, "config": cfg, "best_epoch": best_ep, "best_val_f1": float(best_f1),
                            "curve": curve, "test": metrics(y[test_idx], tp), "train_seconds": train_s,
                            "ms_per_wafer_batch": gpu_ms, "ms_single_cpu": cpu_ms}
    say(f"[{key}] best epoch {best_ep}  test", json.dumps({k: round(v, 4) for k, v in results["runs"][key]["test"].items() if isinstance(v, float)}),
        f"train {train_s:.0f}s")
    save(); del model, cpu; gc.collect()
    if dev == "cuda": torch.cuda.empty_cache()
say("ALL DONE", res_path)
