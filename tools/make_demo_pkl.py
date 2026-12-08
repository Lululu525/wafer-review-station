"""產生一份「長得跟 LSWMD.pkl 一樣」的小型模擬資料，用來在拿到真資料前測試整條流程。

欄位與原始 WM-811K 相同：
  waferMap (2D uint8, 0=晶圓外 1=良品 die 2=不良 die), dieSize, lotName, waferIndex,
  trianTestLabel（原檔就是拼錯的 trian）, failureType（巢狀陣列，如 [['none']]；未標註為空陣列）

用法：python tools/make_demo_pkl.py --n 6000 --out data/LSWMD_demo.pkl
"""
import argparse
import numpy as np
import pandas as pd

CLASSES = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch"]
# 大致模仿真實資料的比例（none 佔多數，Near-full 很少）
WEIGHTS = np.array([0.80, 0.025, 0.004, 0.03, 0.05, 0.02, 0.001, 0.005, 0.007])


def make_map(kind, rng):
    s = int(rng.integers(26, 61))
    yy, xx = np.mgrid[0:s, 0:s]
    c = (s - 1) / 2
    r = np.hypot(yy - c, xx - c) / (s / 2)
    m = np.zeros((s, s), np.uint8)
    inside = r <= 1.0
    m[inside] = 1
    fail = rng.random((s, s)) < 0.03  # 背景隨機壞點
    ang = np.arctan2(yy - c, xx - c)
    if kind == "Center":
        fail |= (r < rng.uniform(0.25, 0.4)) & (rng.random((s, s)) < 0.7)
    elif kind == "Donut":
        a, b = rng.uniform(0.3, 0.45), rng.uniform(0.55, 0.7)
        fail |= (r > a) & (r < b) & (rng.random((s, s)) < 0.7)
    elif kind == "Edge-Ring":
        fail |= (r > 0.85) & (rng.random((s, s)) < 0.75)
    elif kind == "Edge-Loc":
        a0 = rng.uniform(-np.pi, np.pi)
        d = np.angle(np.exp(1j * (ang - a0)))
        fail |= (r > 0.7) & (np.abs(d) < 0.6) & (rng.random((s, s)) < 0.75)
    elif kind == "Loc":
        cy, cx = rng.uniform(0.3, 0.7, 2) * s
        fail |= (np.hypot(yy - cy, xx - cx) < s * 0.12) & (rng.random((s, s)) < 0.75)
    elif kind == "Near-full":
        fail |= rng.random((s, s)) < 0.85
    elif kind == "Random":
        fail |= rng.random((s, s)) < 0.25
    elif kind == "Scratch":
        t = rng.uniform(0, np.pi)
        off = rng.uniform(-0.3, 0.3) * s
        dist = np.abs((xx - c) * np.sin(t) - (yy - c) * np.cos(t) - off)
        L = rng.uniform(0.3, 0.8) * s
        along = np.abs((xx - c) * np.cos(t) + (yy - c) * np.sin(t))
        fail |= (dist < 1.0) & (along < L / 2) & (rng.random((s, s)) < 0.9)
    m[inside & fail] = 2
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--out", default="data/LSWMD_demo.pkl")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    rows = []
    n_lots = max(a.n // 25, 1)
    for i in range(a.n):
        lot = f"lot{(i // 25) + 1:05d}"
        # 少數 lot 故意讓某種缺陷暴增，讓看板的異常警示有東西可抓
        w = WEIGHTS.copy()
        if int(lot[3:]) % 23 == 0:
            w[CLASSES.index("Scratch")] += 0.25
        w /= w.sum()
        kind = rng.choice(CLASSES, p=w)
        m = make_map(kind, rng)
        labeled = rng.random() < 0.6
        ft = np.array([[kind]], dtype=object) if labeled else np.array([], dtype=object).reshape(0, 0)
        tt = np.array([["Training" if rng.random() < 0.3 else "Test"]], dtype=object) if labeled else np.array([], dtype=object).reshape(0, 0)
        rows.append(dict(waferMap=m, dieSize=float((m > 0).sum()), lotName=lot,
                         waferIndex=float(i % 25 + 1), trianTestLabel=tt, failureType=ft))
    df = pd.DataFrame(rows)
    import os
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_pickle(a.out)
    print(f"wrote {a.out}: {len(df)} wafers, {n_lots} lots")


if __name__ == "__main__":
    main()
