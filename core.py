"""工作站的計算邏輯（不含 UI），方便單獨測試。"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from PIL import Image

NONE = "none"

# 缺陷圖樣 → 常見懷疑的製程方向（業界常見的對應，實際仍需以廠內 FDC／機台資料確認）
ROOT_CAUSE_HINTS = {
    "Center": "薄膜沉積／CMP 中心區均勻性",
    "Donut": "沉積或熱製程的環狀不均",
    "Edge-Ring": "蝕刻、清洗、邊緣曝光等邊緣相關製程",
    "Edge-Loc": "邊緣局部：夾具、搬運接觸",
    "Loc": "局部污染、微粒",
    "Random": "環境潔淨度、微粒",
    "Scratch": "晶圓搬運、CMP 刮傷",
    "Near-full": "整片失效：製程或測試機台異常，建議優先停機檢查",
}

PALETTE = np.array([[246, 246, 246], [170, 210, 190], [214, 54, 54]], np.uint8)  # 晶圓外 / 良品 die / 不良 die


@dataclass
class Params:
    tau: float = 0.90              # 自動放行門檻
    force_review: tuple = ()       # 預測為這些類別時一律人工確認
    sec_per_review: float = 20.0   # 每片人工複判秒數
    hours_per_shift: float = 7.0   # 每人每班有效工時
    wage: float = 450.0            # 複判人員時薪（NT$）
    human_acc: float = 0.97        # 人工複判準確率（假設）
    c_miss: float = 30000.0        # 漏判：有缺陷卻判成 none
    c_false: float = 2000.0        # 誤報：none 判成缺陷（白忙一場）
    c_wrong: float = 8000.0        # 錯類：缺陷判成別種缺陷（追錯方向）
    human_miss_share: float = 0.0  # 人工錯判中屬於「漏判」的比例（其餘以錯類計價）


def load_pool(path: str, prefix: str = ""):
    """prefix="" → 測試集（有真實標籤）；prefix="unlabeled_" → 未標註的新進線晶圓。"""
    df = pd.read_csv(os.path.join(path, f"{prefix}predictions.csv"))
    maps = np.load(os.path.join(path, f"{prefix}maps.npz"))["maps"]
    assert len(df) == len(maps), f"{prefix}predictions.csv 與 maps 筆數不一致"
    df["row"] = np.arange(len(df))
    dup = df["wafer_id"].duplicated(keep=False)
    df.loc[dup, "wafer_id"] = df.loc[dup, "wafer_id"] + "#" + df.loc[dup, "row"].astype(str)
    return df, maps


def load_artifacts(path: str):
    df, maps = load_pool(path)
    meta = json.load(open(os.path.join(path, "meta.json"), encoding="utf-8"))
    return df, maps, meta


def top_k(row: pd.Series, classes: list[str], k: int = 3):
    p = np.array([row[f"p_{c}"] for c in classes])
    idx = np.argsort(-p)[:k]
    return [(classes[i], float(p[i])) for i in idx]


def wafer_png(m: np.ndarray, size: int = 160) -> Image.Image:
    return Image.fromarray(PALETTE[np.clip(m, 0, 2)]).resize((size, size), Image.NEAREST)


def sample_batch(df: pd.DataFrame, n_target: int, seed: int) -> pd.DataFrame:
    """模擬「今天進線」：隨機抽整個 lot，直到片數達到目標。"""
    rng = np.random.default_rng(seed)
    lots = np.array(df["lot"].unique(), dtype=object)
    rng.shuffle(lots)
    sizes = df.groupby("lot").size()
    picked, total = [], 0
    for l in lots:
        picked.append(l)
        total += sizes[l]
        if total >= n_target:
            break
    return df[df["lot"].isin(picked)].copy()


def route(df: pd.DataFrame, p: Params) -> np.ndarray:
    """回傳 True = 自動放行，False = 送人工複判。"""
    return (df["conf"].to_numpy() >= p.tau) & ~df["pred"].isin(p.force_review).to_numpy()


def evaluate(df: pd.DataFrame, auto: np.ndarray, p: Params) -> dict:
    """算出這種分流方式的人力、錯判與成本。
    有真實標籤的晶圓：直接數錯幾片。
    沒有標籤的晶圓（新進線）：用校正後的機率估「期望錯判數」，例如模型判 none、p_none=0.97，就當作有 0.03 片漏判。
    """
    lab, pred = df["label"].to_numpy(dtype=object), df["pred"].to_numpy()
    known = pd.notna(df["label"]).to_numpy()
    n = len(df)
    n_review = int((~auto).sum())
    a_k, a_u = auto & known, auto & ~known
    miss = float((a_k & (lab != NONE) & (pred == NONE)).sum())
    false = float((a_k & (lab == NONE) & (pred != NONE)).sum())
    wrong = float((a_k & (lab != NONE) & (pred != NONE) & (pred != lab)).sum())
    if a_u.any():
        p_none = df[f"p_{NONE}"].to_numpy()
        conf = df["conf"].to_numpy()
        miss += float((1 - p_none)[a_u & (pred == NONE)].sum())
        false += float(p_none[a_u & (pred != NONE)].sum())
        wrong += float(np.clip(1 - conf - p_none, 0, None)[a_u & (pred != NONE)].sum())
    human_err = n_review * (1 - p.human_acc)
    hours = n_review * p.sec_per_review / 3600
    labor = hours * p.wage
    human_unit = p.human_miss_share * p.c_miss + (1 - p.human_miss_share) * p.c_wrong
    err_cost = miss * p.c_miss + false * p.c_false + wrong * p.c_wrong + human_err * human_unit
    return dict(
        n=n, n_auto=n - n_review, n_review=n_review, review_rate=n_review / max(n, 1),
        miss=miss, false=false, wrong=wrong, human_err=human_err,
        auto_errors=miss + false + wrong, total_errors=miss + false + wrong + human_err,
        error_rate=(miss + false + wrong + human_err) / max(n, 1),
        hours=hours, fte=hours / p.hours_per_shift, labor=labor, err_cost=err_cost, total_cost=labor + err_cost,
        estimated=bool((~known).any()),
    )


def strategies(df: pd.DataFrame, p: Params) -> pd.DataFrame:
    rows = {
        "全部人工判": evaluate(df, np.zeros(len(df), bool), p),
        "全部交給 AI": evaluate(df, np.ones(len(df), bool), p),
        f"AI＋人工複判（τ={p.tau:.2f}）": evaluate(df, route(df, p), p),
    }
    return pd.DataFrame(rows).T.drop(columns=["estimated"], errors="ignore").astype(float)


def tradeoff_curve(df: pd.DataFrame, p: Params, n_per_day: int, grid=None) -> pd.DataFrame:
    """掃過所有門檻，換算成「每天 n_per_day 片」的人力與成本。"""
    grid = np.round(np.linspace(0, 1, 101), 2) if grid is None else grid
    out = []
    scale = n_per_day / len(df)
    for t in grid:
        q = Params(**{**p.__dict__, "tau": float(t)})
        r = evaluate(df, route(df, q), q)
        out.append(dict(tau=t, review_rate=r["review_rate"], error_rate=r["error_rate"],
                        auto_error_rate=r["auto_errors"] / max(r["n_auto"], 1),
                        fte=r["fte"] * scale, labor=r["labor"] * scale, err_cost=r["err_cost"] * scale,
                        total_cost=r["total_cost"] * scale, miss=r["miss"] * scale))
    return pd.DataFrame(out)


def lot_alerts(batch: pd.DataFrame, history: pd.DataFrame, label_col: str = "final") -> pd.DataFrame:
    """兩條規則：(1) lot 缺陷率高於歷史平均 + 2σ；(2) 單一缺陷類別在 lot 內 ≥ 20% 且至少 3 片。Near-full 出現就警示。"""
    hist = history.groupby("lot")["pred"].apply(lambda s: (s != NONE).mean())
    limit = hist.mean() + 2 * hist.std()
    alerts = []
    for lot, g in batch.groupby("lot"):
        lbl = g[label_col]
        rate = (lbl != NONE).mean()
        vc = lbl[lbl != NONE].value_counts()
        if len(g) >= 5 and rate > limit:
            top = vc.index[0] if len(vc) else "-"
            alerts.append(dict(lot=lot, 規則="缺陷率異常", 說明=f"缺陷率 {rate:.0%}（管制上限 {limit:.0%}）", 主要圖樣=top))
        for cls, c in vc.items():
            if cls == "Near-full" or (c >= 3 and c / len(g) >= 0.2 and len(g) >= 5):
                alerts.append(dict(lot=lot, 規則="圖樣集中", 說明=f"{cls} {c}/{len(g)} 片", 主要圖樣=cls))
    a = pd.DataFrame(alerts, columns=["lot", "規則", "說明", "主要圖樣"])
    if len(a):
        a["建議追查方向"] = a["主要圖樣"].map(ROOT_CAUSE_HINTS).fillna("-")
        a = a.drop_duplicates(["lot", "主要圖樣"])
    return a, float(limit)
