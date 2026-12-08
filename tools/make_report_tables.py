"""重現報告中所有表格數字（逐片預測 → 表格）。用法：python tools/make_report_tables.py [artifacts目錄] [輸出目錄]
所有分流結果皆套用 Near-full 強制人工規則；「每日 2,000 片」= 測試集原始片數 × 2000 / 34447，未取整數值另存於 CSV。"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import core
from core import Params
ART = sys.argv[1] if len(sys.argv) > 1 else "artifacts"; OUT = sys.argv[2] if len(sys.argv) > 2 else "report_tables"
os.makedirs(OUT, exist_ok=True)
te, _, meta = core.load_artifacts(ART); va = pd.read_csv(os.path.join(ART, "val_predictions.csv")); un, _ = core.load_pool(ART, "unlabeled_")
CL = meta["classes"]; T = meta["temperature"]; base = Params(force_review=("Near-full",))
P = lambda **kw: Params(**{**base.__dict__, **kw})

def ece(conf, correct, nb=15):
    e = 0.0; edges = np.linspace(0, 1, nb + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return e
rows = []
for name, d in [("val", va), ("test", te)]:
    p = d[[f"p_{c}" for c in CL]].to_numpy(); y = d["label"].map({c: i for i, c in enumerate(CL)}).to_numpy()
    # 由校正後機率還原校正前：softmax(T * log p)
    lp = np.log(np.clip(p, 1e-12, 1)) * T; pu = np.exp(lp - lp.max(1, keepdims=True)); pu /= pu.sum(1, keepdims=True)
    rows.append(dict(set=name, ece_before=ece(pu.max(1), (pu.argmax(1) == y).astype(float)), ece_after=ece(p.max(1), (p.argmax(1) == y).astype(float))))
pd.DataFrame(rows).to_csv(f"{OUT}/ece.csv", index=False); print(pd.DataFrame(rows).round(4))

def raw(d, p):
    a = core.route(d, p); r = core.evaluate(d, a, p); r["tau"] = p.tau; return r
t4 = []
for t in [0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99]:
    for name, d in [("test", te), ("val", va)]:
        r = raw(d, P(tau=t)); t4.append(dict(set=name, tau=t, n=r["n"], n_auto=r["n_auto"], n_review=r["n_review"], auto_rate=r["n_auto"]/r["n"], review_rate=r["review_rate"],
              model_miss=r["miss"], model_false=r["false"], model_wrong=r["wrong"], model_err=r["auto_errors"], auto_err_rate=r["auto_errors"]/max(r["n_auto"],1),
              human_err=r["human_err"], overall_err_rate=r["error_rate"]))
pd.DataFrame(t4).to_csv(f"{OUT}/table4_thresholds_raw.csv", index=False)
cv = core.tradeoff_curve(va, base, 2000); tv = float(cv.loc[cv.total_cost.idxmin(), "tau"])
ct = core.tradeoff_curve(te, base, 2000); tt = float(ct.loc[ct.total_cost.idxmin(), "tau"])
sc = 2000 / len(te); t6 = []
for lab, a, p in [("all_human", np.zeros(len(te), bool), base), ("all_ai", np.ones(len(te), bool), base),
                  ("tau0.90", None, P(tau=0.90)), (f"tau{tt:.2f}_test_scan", None, P(tau=tt)), (f"tau{tv:.2f}_val_selected", None, P(tau=tv))]:
    a = core.route(te, p) if a is None else a; r = core.evaluate(te, a, p)
    t6.append(dict(scenario=lab, raw_review=r["n_review"], raw_miss=r["miss"], raw_false=r["false"], raw_wrong=r["wrong"], raw_human_err=r["human_err"],
                   per2000_review=r["n_review"]*sc, per2000_fte=r["fte"]*sc, per2000_model_err=r["auto_errors"]*sc, per2000_human_err=r["human_err"]*sc,
                   per2000_total_err=r["total_errors"]*sc, per2000_miss=r["miss"]*sc, per2000_labor=r["labor"]*sc, per2000_err_cost=r["err_cost"]*sc, per2000_total_cost=r["total_cost"]*sc))
pd.DataFrame(t6).to_csv(f"{OUT}/table6_scenarios_raw.csv", index=False); print(pd.DataFrame(t6).round(2).T)
print("val-selected tau", tv, "test-scan tau", tt)
# 依真實類別與依預測類別的分流
t5 = []
for t in [0.90, 0.97, 0.98]:
    a = core.route(te, P(tau=t))
    for by in ["label", "pred"]:
        for c in CL:
            m = (te[by] == c).to_numpy(); ac = a & m
            t5.append(dict(tau=t, by=by, cls=c, n=int(m.sum()), n_review=int((~a & m).sum()), auto_wrong=int((ac & (te.pred != te.label).to_numpy()).sum()),
                           auto_miss=int((ac & (te.label != "none").to_numpy() & (te.pred == "none").to_numpy()).sum())))
pd.DataFrame(t5).to_csv(f"{OUT}/table5_by_class_raw.csv", index=False)
d5 = pd.DataFrame(t5); print(d5[d5.cls.isin(["Near-full", "Scratch"])].to_string(index=False))
nf = te[(te.label == "Near-full") & (te.pred != "Near-full")][["wafer_id", "pred", "conf", "p_Near-full"]]; print("Near-full misclassified:\n", nf.to_string(index=False))
# 未標註 vs 測試集，同口徑（模型預測）
for name, d in [("test", te), ("unlabeled", un)]:
    a = core.route(d, P(tau=0.90)); print(name, "auto%", round(100*a.mean(), 2), "review per2000", round(2000*(~a).mean(), 1), "pred_none%", round(100*(d.pred == "none").mean(), 1), "pred_Loc%", round(100*(d.pred == "Loc").mean(), 1), "die_median", d.die_size.median())
print("test true none", int((te.label == "none").sum()), round(100*(te.label == "none").mean(), 2))
# 未標註樣本依是否與有標註 lot 重疊拆分（表 9）
sp = os.path.join(ART, "lot_split.csv")
if os.path.exists(sp):
    lab_lots = set(pd.read_csv(sp)["lot"].astype(str)); un["lot"] = un["lot"].astype(str); rows = []
    for nm, d in [("fresh", un[~un.lot.isin(lab_lots)]), ("overlap", un[un.lot.isin(lab_lots)]), ("all", un)]:
        a = core.route(d, P(tau=0.90)); rows.append(dict(group=nm, lots=d.lot.nunique(), wafers=len(d), n_auto=int(a.sum()), n_review=int((~a).sum()), auto_rate=a.mean(), review_per2000=2000*(~a).mean()))
    pd.DataFrame(rows).to_csv(f"{OUT}/table9_unlabeled_groups.csv", index=False); print(pd.DataFrame(rows))
