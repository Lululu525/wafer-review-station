"""晶圓缺陷 AI 初判＋人工複判工作站
執行：streamlit run app.py
"""
import io
import os
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# 相容舊版 Streamlit（<1.50 沒有 width="stretch"，改用 use_container_width），讓沒有網路的電腦也能直接 demo
def _compat(fn):
    def wrapped(*a, **k):
        if k.get("width") == "stretch":
            try:
                return fn(*a, **k)
            except TypeError:
                k.pop("width"); k["use_container_width"] = True
        return fn(*a, **k)
    return wrapped
for _name in ("button", "dataframe", "plotly_chart", "download_button"):
    setattr(st, _name, _compat(getattr(st, _name)))

import sys as _sys
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core
from core import NONE, Params

ART_DIR = os.environ.get("WAFER_ARTIFACTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts"))
LOG_PATH = os.path.join("logs", "review_log.csv")
PAGE = 8  # 複判佇列一頁幾片

st.set_page_config(page_title="晶圓缺陷 AI 初判工作站", page_icon="🔬", layout="wide")


# ---------- 資料 ----------
@st.cache_resource
def load():
    return core.load_artifacts(ART_DIR)


if not os.path.exists(os.path.join(ART_DIR, "predictions.csv")):
    st.error(f"找不到 `{ART_DIR}/predictions.csv`。請先跑 `01_train_wm811k.ipynb`，把下載的 artifacts.zip 解壓到 `{ART_DIR}/`。")
    st.stop()

DF, MAPS, META = load()


@st.cache_resource
def load_unlabeled():
    if os.path.exists(os.path.join(ART_DIR, "unlabeled_predictions.csv")):
        return core.load_pool(ART_DIR, "unlabeled_")
    return None, None


UDF, UMAPS = load_unlabeled()
POOLS = {"未標註新晶圓（模擬每天新進線）": (UDF, UMAPS), "測試集（有標準答案，可對答案）": (DF, MAPS)}
POOLS = {k: v for k, v in POOLS.items() if v[0] is not None}
CLASSES = META["classes"]
DEFECTS = [c for c in CLASSES if c != NONE]


@st.cache_data
def wafer_img(src: str, row: int, size: int = 150) -> bytes:
    buf = io.BytesIO()
    core.wafer_png(POOLS[src][1][row], size).save(buf, format="PNG")
    return buf.getvalue()


@st.cache_data
def get_batch(src: str, n: int, seed: int) -> pd.DataFrame:
    return core.sample_batch(POOLS[src][0], n, seed)


@st.cache_data
def get_curve(param_items: tuple, n_per_day: int) -> pd.DataFrame:
    return core.tradeoff_curve(DF, Params(**dict(param_items)), n_per_day)


ss = st.session_state
ss.setdefault("seed", 1)
ss.setdefault("reviews", {})  # wafer_id -> dict
ss.setdefault("tau", 0.90)


def ntd(x: float) -> str:
    return f"{x/1e4:,.1f} 萬元" if abs(x) >= 1e4 else f"{x:,.0f} 元"


def set_tau(v):
    ss.tau = float(v)


# ---------- 側邊欄：情境與假設 ----------
with st.sidebar:
    st.header("🏭 今日情境")
    src = st.radio("進料來源", list(POOLS), help="未標註晶圓沒有標準答案，錯判數用模型校正後的機率估計")
    n_day = st.number_input("每日進料片數", 200, 20000, 2000, step=100)
    if st.button("🔄 下一批進料", width="stretch"):
        ss.seed += 1
    reviewer = st.text_input("複判人員", "Lulu")

    st.header("🎚️ 分流設定")
    st.slider("自動放行門檻 τ（信心 ≥ τ 直接結案）", 0.0, 1.0, step=0.01, key="tau")
    force = st.multiselect("預測為以下類別時，一律人工確認", DEFECTS, default=["Near-full"],
                           help="高風險類別就算模型很有把握，也要人看過才放行")

    with st.expander("👷 人力假設", expanded=False):
        sec = st.number_input("每片複判秒數", 5, 120, 20)
        hrs = st.number_input("每人每班有效工時（小時）", 4.0, 12.0, 7.0, step=0.5)
        wage = st.number_input("複判人員時薪（NT$）", 150, 2000, 450, step=50)
        hacc = st.slider("人工複判準確率（假設）", 0.80, 1.00, 0.97, 0.01)
    with st.expander("💸 錯判成本假設（NT$／片）", expanded=False):
        c_miss = st.number_input("漏判：有缺陷判成 none", 0, 500000, 30000, step=1000)
        c_wrong = st.number_input("錯類：判成別種缺陷", 0, 500000, 8000, step=1000)
        c_false = st.number_input("誤報：none 判成缺陷", 0, 500000, 2000, step=500)
    with st.expander("🤖 模型資訊"):
        st.write(f"測試集 {META['n_test']:,} 片（依 lot 切分，訓練時沒看過）")
        st.write(f"整體準確率 {META['test_accuracy']:.1%}　macro-F1 {META['test_macro_f1']:.3f}")
        st.write(f"溫度校正 T = {META['temperature']:.3f}")
        cm_path = os.path.join(ART_DIR, "confusion_matrix.png")
        if os.path.exists(cm_path):
            st.image(cm_path)

P = Params(tau=ss.tau, force_review=tuple(force), sec_per_review=sec, hours_per_shift=hrs, wage=wage,
           human_acc=hacc, c_miss=c_miss, c_false=c_false, c_wrong=c_wrong)

# ---------- 今日批次 ----------
batch = get_batch(src, int(n_day), ss.seed).copy()
HAS_TRUTH = batch["label"].notna().all()
batch["auto"] = core.route(batch, P)
reviewed = batch["wafer_id"].map(lambda w: ss.reviews.get(w, {}).get("final"))
batch["final"] = np.where(batch["auto"], batch["pred"], reviewed.fillna(batch["pred"]))
batch["status"] = np.where(batch["auto"], "自動放行", np.where(reviewed.notna(), "已複判", "待複判"))
queue = batch[batch["status"] == "待複判"].sort_values("conf")
n_rev_total = int((~batch["auto"]).sum())
n_rev_done = int((batch["status"] == "已複判").sum())

st.title("🔬 晶圓缺陷 AI 初判＋人工複判工作站")
st.caption(f"今日進料第 {ss.seed} 批：{batch['lot'].nunique()} 個 lot、{len(batch):,} 片晶圓　｜　來源：{src}　｜　資料：WM-811K（{META.get('source', '')}）")

tabs = st.tabs(["📊 今日總覽", "🎚️ 門檻決策", "🔍 複判佇列", "🏭 良率看板", "📝 複判紀錄"])

# ---------- 今日總覽 ----------
with tabs[0]:
    # 今天缺陷最多的 lot：已複判用人工結果，其餘用 AI 判定
    lot_def = (batch.assign(缺陷=batch["final"] != core.NONE)
               .groupby("lot").agg(片數=("缺陷", "size"), 缺陷片數=("缺陷", "sum"))
               .sort_values(["缺陷片數", "片數"], ascending=False))
    top_lot, top = lot_def.index[0], lot_def.iloc[0]
    top_cls = batch.loc[(batch["lot"] == top_lot) & (batch["final"] != core.NONE), "final"].value_counts()
    st.warning(f"🚩 今天缺陷最多的 lot：**{top_lot}**　{int(top['缺陷片數'])}／{int(top['片數'])} 片有缺陷"
               + (f"，以 {top_cls.index[0]} 為主" if len(top_cls) else "") + "　→ 建議優先到「良率看板」追查")

    r = core.evaluate(batch, batch["auto"].to_numpy(), P)
    c = st.columns(6)
    c[0].metric(f"自動放行（{1 - r['review_rate']:.1%}）", f"{r['n_auto']:,} 片")
    c[1].metric(f"送人工複判（{r['review_rate']:.1%}）", f"{r['n_review']:,} 片")
    c[2].metric("複判進度", f"{n_rev_done}/{n_rev_total}")
    c[3].metric(f"全時人力（{P.hours_per_shift:g} 小時／人）", f"{r['fte']:.2f} 人")
    c[4].metric(f"預估錯判（漏判 {r['miss']:.1f} 片）", f"{r['total_errors']:.1f} 片")
    c[5].metric("預估當日成本（NT$）", ntd(r["total_cost"]))

    st.subheader("三種做法比一比（今日這批）")
    s = core.strategies(batch, P)
    show = pd.DataFrame({
        "人工複判片數": s["n_review"].astype(int),
        f"全時人力（每人每天 {P.hours_per_shift:g} 小時）": s["fte"].round(2),
        "預估錯判（片）": s["total_errors"].astype(float).round(1),
        "其中漏判（片）": s["miss"].astype(float).round(1),
        "人力成本": s["labor"].map("NT$ {:,.0f}".format),
        "錯判成本": s["err_cost"].map("NT$ {:,.0f}".format),
        "總成本": s["total_cost"].map("NT$ {:,.0f}".format),
    })
    st.dataframe(show, width="stretch")
    st.caption("自動放行／送人工的比例，分母都是這批全部晶圓，且已套用「一律人工確認」的類別規則。人工錯判一律以「錯類」成本計價。")
    st.caption(("錯判數用標準答案實際計算" if HAS_TRUTH else "這批晶圓沒有標準答案，模型的錯判數用「校正後機率」估計（例如判 none、信心 97%，就算 0.03 片可能漏判）")
               + "；人工部分以「片數 ×（1 − 人工準確率）」估計。成本數字都是側邊欄的假設值，可依現場調整。")

    left, right = st.columns(2)
    with left:
        st.subheader("模型判定分布")
        vc = batch["pred"].value_counts().reindex(CLASSES, fill_value=0).reset_index()
        vc.columns = ["類別", "片數"]
        fig = px.bar(vc, x="類別", y="片數", color_discrete_sequence=["#4C78A8"])
        fig.update_layout(height=320, margin=dict(t=10, b=10))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("信心分布與門檻")
        fig = px.histogram(batch, x="conf", nbins=40, color="auto",
                           color_discrete_map={True: "#59A14F", False: "#E15759"},
                           labels={"conf": "模型信心", "auto": "自動放行"})
        fig.add_vline(x=P.tau, line_dash="dash", annotation_text=f"τ={P.tau:.2f}")
        fig.update_layout(height=320, margin=dict(t=10, b=10), yaxis_type="log", yaxis_title="片數（對數）")
        st.plotly_chart(fig, width="stretch")

# ---------- 門檻決策 ----------
with tabs[1]:
    st.markdown(f"用全部測試資料（{len(DF):,} 片）掃過每個門檻，換算成 **每天 {int(n_day):,} 片** 的人力與成本。")
    cur = get_curve(tuple(sorted({**P.__dict__}.items())), int(n_day))
    best = cur.loc[cur["total_cost"].idxmin()]
    now = cur.iloc[(cur["tau"] - P.tau).abs().argmin()]

    a, b, c3 = st.columns([1, 1, 1.2])
    a.metric(f"目前門檻（每日 {ntd(now['total_cost'])}）", f"τ = {P.tau:.2f}")
    b.metric(f"成本最低門檻（每日 {ntd(best['total_cost'])}）", f"τ = {best['tau']:.2f}")
    with c3:
        st.write(f"最佳門檻下：人工複判 **{best['review_rate']:.1%}**、需要 **{best['fte']:.2f} 人**、整體錯判率 **{best['error_rate']:.2%}**")
        st.button(f"套用 τ = {best['tau']:.2f}", on_click=set_tau, args=(best["tau"],), type="primary")

    left, right = st.columns(2)
    with left:
        st.subheader("人工量 vs 錯判率")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=cur["review_rate"] * 100, y=cur["error_rate"] * 100, mode="lines",
                                 name="整體錯判率", customdata=cur["tau"],
                                 hovertemplate="τ=%{customdata:.2f}<br>人工 %{x:.1f}%<br>錯判 %{y:.2f}%<extra></extra>"))
        fig.add_trace(go.Scatter(x=[now["review_rate"] * 100], y=[now["error_rate"] * 100], mode="markers",
                                 marker=dict(size=13, color="#E15759"), name="目前"))
        fig.add_trace(go.Scatter(x=[best["review_rate"] * 100], y=[best["error_rate"] * 100], mode="markers",
                                 marker=dict(size=13, symbol="star", color="#59A14F"), name="成本最低"))
        fig.update_layout(xaxis_title="送人工複判比例（%）", yaxis_title="整體錯判率（%）", height=380, margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
    with right:
        st.subheader("每日成本 vs 門檻")
        m = cur.melt(id_vars="tau", value_vars=["labor", "err_cost", "total_cost"], var_name="項目", value_name="NT$")
        m["項目"] = m["項目"].map({"labor": "人力成本", "err_cost": "錯判成本", "total_cost": "總成本"})
        fig = px.line(m, x="tau", y="NT$", color="項目",
                      color_discrete_map={"人力成本": "#4C78A8", "錯判成本": "#F28E2B", "總成本": "#333333"})
        fig.add_vline(x=P.tau, line_dash="dash", line_color="#E15759")
        fig.add_vline(x=best["tau"], line_dash="dot", line_color="#59A14F")
        fig.update_layout(xaxis_title="門檻 τ", yaxis_title="NT$（對數刻度）", yaxis_type="log", height=380, margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
    st.caption("曲線左端 = 全部交給 AI，右端 = 幾乎全部人工。調整側邊欄的時薪或漏判成本，最佳門檻會跟著移動。")

# ---------- 複判佇列 ----------
with tabs[2]:
    st.progress(n_rev_done / max(n_rev_total, 1), text=f"今日待複判 {n_rev_total} 片，已完成 {n_rev_done} 片，剩 {len(queue)} 片（信心最低的排最前面）")
    if queue.empty:
        st.success("🎉 今天的複判都做完了！")
    else:
        page = queue.head(PAGE)
        with st.form(f"review_{ss.seed}_{n_rev_done}"):
            choices = {}
            cols = st.columns(4)
            for i, (_, row) in enumerate(page.iterrows()):
                with cols[i % 4]:
                    st.image(wafer_img(src, int(row["row"])), width=150)
                    st.markdown(f"**{row['wafer_id']}**　信心 {row['conf']:.0%}")
                    tk = core.top_k(row, CLASSES)
                    st.caption("模型建議：" + " · ".join(f"{c} {p:.0%}" for c, p in tk))
                    choices[row["wafer_id"]] = (row, st.selectbox("最終判定", CLASSES, index=CLASSES.index(tk[0][0]),
                                                                key=f"sel_{row['wafer_id']}"))
            st.caption("圖例：灰＝晶圓外、綠＝良品 die、紅＝不良 die")
            if st.form_submit_button(f"✅ 確認本頁 {len(page)} 片", type="primary"):
                ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                recs = []
                for wid, (row, final) in choices.items():
                    rec = dict(time=ts, reviewer=reviewer, wafer_id=wid, lot=row["lot"], model_pred=row["pred"],
                               model_conf=round(float(row["conf"]), 4), final=final, overridden=final != row["pred"],
                               true_label=row["label"])
                    ss.reviews[wid] = rec
                    recs.append(rec)
                os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
                pd.DataFrame(recs).to_csv(LOG_PATH, mode="a", index=False, header=not os.path.exists(LOG_PATH))
                st.rerun()

# ---------- 良率看板 ----------
with tabs[3]:
    alerts, limit = core.lot_alerts(batch, DF, "final")
    if len(alerts):
        st.error(f"⚠️ 今日有 {alerts['lot'].nunique()} 個 lot 觸發警示，建議通知製程工程師")
        st.dataframe(alerts, width="stretch", hide_index=True)
    else:
        st.success("今日各 lot 缺陷狀況都在管制範圍內")
    st.caption(f"規則：lot 缺陷率 > 歷史平均＋2σ（{limit:.0%}）；或單一圖樣佔 lot ≥ 20% 且 ≥ 3 片；Near-full 出現即警示。待複判的片暫以模型判定計。")

    per = batch[batch["final"] != NONE].groupby(["lot", "final"]).size().reset_index(name="片數")
    if len(per):
        order = per.groupby("lot")["片數"].sum().sort_values(ascending=False).index.tolist()
        fig = px.bar(per, x="lot", y="片數", color="final", category_orders={"lot": order, "final": DEFECTS},
                     labels={"final": "缺陷圖樣"},
                     color_discrete_map=dict(zip(DEFECTS, px.colors.qualitative.Safe)))
        fig.update_layout(height=420, xaxis_title="Lot（依缺陷片數排序）", margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
    with st.expander("缺陷圖樣 → 常見懷疑方向（參考）"):
        st.table(pd.DataFrame({"圖樣": list(core.ROOT_CAUSE_HINTS), "常見懷疑方向": list(core.ROOT_CAUSE_HINTS.values())}))

# ---------- 複判紀錄 ----------
with tabs[4]:
    if not ss.reviews:
        st.info("還沒有複判紀錄。到「複判佇列」確認幾片看看。")
    else:
        log = pd.DataFrame(ss.reviews.values())
        a, b, c3 = st.columns(3)
        a.metric("本次已複判", f"{len(log)} 片")
        b.metric("推翻模型比例", f"{log['overridden'].mean():.1%}")
        c3.metric("平均模型信心", f"{log['model_conf'].mean():.0%}")
        st.subheader("哪些類別最常被人推翻？（可優先補資料、重新訓練）")
        by = log.groupby("model_pred").agg(複判片數=("wafer_id", "size"), 推翻比例=("overridden", "mean"))
        st.dataframe(by.sort_values("推翻比例", ascending=False).style.format({"推翻比例": "{:.0%}"}), width="stretch")
        st.dataframe(log.drop(columns=["true_label"]), width="stretch", hide_index=True)
        st.download_button("⬇️ 下載複判紀錄 CSV", log.to_csv(index=False).encode("utf-8-sig"), "review_log.csv", "text/csv")
        known = log["true_label"].notna()
        if known.any() and st.checkbox("示範用：跟標準答案對答案（只限測試集的晶圓）"):
            log = log[known]
            st.write(f"人工最終判定正確率 **{(log['final'] == log['true_label']).mean():.1%}**，"
                     f"同一批若直接用模型答案：**{(log['model_pred'] == log['true_label']).mean():.1%}**")
