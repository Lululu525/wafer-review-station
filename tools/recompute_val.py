import json, numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit
import gc
df = pd.read_pickle("/home/claude/rawdata/lswmd_modern.pkl")
def first_str(x):
    a = np.asarray(x, dtype=object).ravel(); return str(a[0]) if a.size else None
label = df["failureType"].map(first_str); lot = df["lotName"].astype(str)
CLASSES = ["none","Center","Donut","Edge-Loc","Edge-Ring","Loc","Near-full","Random","Scratch"]
mask = label.notna().to_numpy()
unl_lots = set(lot[~mask]); 
lab = pd.DataFrame({"waferMap": df["waferMap"].values[mask], "lot": lot.values[mask], "waferIndex": df["waferIndex"].values[mask], "dieSize": df["dieSize"].values[mask], "label": label.values[mask]})
lab_lots = set(lab["lot"]); del df, label, lot; gc.collect()
lab = lab[lab["label"].isin(CLASSES)].reset_index(drop=True)
y = lab["label"].map({c:i for i,c in enumerate(CLASSES)}).to_numpy(); groups = lab["lot"].to_numpy()
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42); trval, test = next(gss.split(np.zeros(len(y)), y, groups))
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=42); tr, va = next(gss2.split(trval, y[trval], groups[trval])); val = trval[va]
pred = pd.read_csv("/home/claude/wafer-review-station/artifacts/predictions.csv")
print("test match:", len(test)==len(pred), (lab.iloc[test]["lot"].values==pred["lot"].values).all())
def resize_nn(m, s=64):
    m=np.asarray(m); h,w=m.shape; return m[(np.arange(s)*h/s).astype(int)][:,(np.arange(s)*w/s).astype(int)].astype(np.uint8)
X = np.stack([resize_nn(m) for m in lab.iloc[val]["waferMap"]])
class WaferCNN(nn.Module):
    def __init__(s,n):
        super().__init__()
        def blk(i,o): return nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU(),nn.Conv2d(o,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU(),nn.MaxPool2d(2))
        s.f=nn.Sequential(blk(2,32),blk(32,64),blk(64,128)); s.head=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(0.3),nn.Linear(128,n))
    def forward(s,x): return s.head(s.f(x))
m=WaferCNN(9); m.load_state_dict(torch.load("/home/claude/wafer-review-station/artifacts/wafer_cnn.pt",map_location="cpu")); m.eval()
T=json.load(open("/home/claude/wafer-review-station/artifacts/meta.json"))["temperature"]
P=[]
with torch.no_grad():
    for s in range(0,len(X),1024):
        xb=torch.from_numpy(X[s:s+1024]); P.append((m(torch.stack([(xb>=1).float(),(xb==2).float()],1))/T).softmax(1).numpy())
P=np.concatenate(P)
v=lab.iloc[val][["lot","waferIndex","dieSize"]].reset_index(drop=True); v.columns=["lot","wafer_index","die_size"]
v.insert(0,"wafer_id",[f"{l}-W{int(w):02d}" for l,w in zip(v.lot,v.wafer_index)])
v["label"]=[CLASSES[i] for i in y[val]]; v["pred"]=[CLASSES[i] for i in P.argmax(1)]; v["conf"]=P.max(1).round(5)
for k,c in enumerate(CLASSES): v[f"p_{c}"]=P[:,k].round(5)
v.to_csv("/home/claude/wafer-review-station/artifacts/val_predictions.csv",index=False)
u=pd.read_csv("/home/claude/wafer-review-station/artifacts/unlabeled_predictions.csv")
ul=set(u.lot.astype(str))
print("val acc", (v.label==v.pred).mean(), "n", len(v))
print("unlabeled sample lots:", len(ul), "overlap with labeled lots:", len(ul & lab_lots), "overlap with test lots:", len(ul & set(pred.lot)))
print("lots in whole dataset that have both labeled & unlabeled wafers:", len(lab_lots & unl_lots))
