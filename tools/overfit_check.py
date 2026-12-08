"""比較訓練／驗證／測試三組的表現，檢查過擬合。
用法：python tools/overfit_check.py labeled64.npz artifacts（labeled64.npz 為有標註晶圓縮成 64×64 的陣列）"""
import gc, json, os, sys
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import f1_score
src, art = sys.argv[1], sys.argv[2]
CL = ["none","Center","Donut","Edge-Loc","Edge-Ring","Loc","Near-full","Random","Scratch"]
d = np.load(src)  # labeled64.npz：X(64×64)、y、lot，順序與 notebook 的有標註資料相同
maps, y, g = d["X"], d["y"], d["lot"]
tv, te = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(np.zeros(len(g)), groups=g))
tr, va = next(GroupShuffleSplit(1, test_size=0.125, random_state=42).split(tv, groups=g[tv])); tr, va = tv[tr], tv[va]
def rz(a, s=64):
    a = np.asarray(a); h, w = a.shape; return a[(np.arange(s)*h/s).astype(int)][:, (np.arange(s)*w/s).astype(int)].astype(np.uint8)
class WaferCNN(nn.Module):
    def __init__(s, n):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU(),nn.Conv2d(o,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU(),nn.MaxPool2d(2))
        s.f = nn.Sequential(blk(2,32),blk(32,64),blk(64,128)); s.head = nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(0.3),nn.Linear(128,n))
    def forward(s, x): return s.head(s.f(x))
net = WaferCNN(9); net.load_state_dict(torch.load(os.path.join(art,"wafer_cnn.pt"), map_location="cpu")); net.eval()
T = json.load(open(os.path.join(art,"meta.json")))["temperature"]
def ece(p, yy, nb=15):
    c = p.max(1); ok = (p.argmax(1)==yy).astype(float); e=0; ed=np.linspace(0,1,nb+1)
    for lo,hi in zip(ed[:-1],ed[1:]):
        k=(c>lo)&(c<=hi)
        if k.any(): e+=k.mean()*abs(ok[k].mean()-c[k].mean())
    return e
rows=[]
for name, idx in [("train",tr),("val",va),("test",te)]:
    P=[]
    with torch.no_grad():
        for s in range(0,len(idx),2048):
            xb=torch.from_numpy(maps[idx[s:s+2048]])
            P.append((net(torch.stack([(xb>=1).float(),(xb==2).float()],1))/T).softmax(1).numpy())
    P=np.concatenate(P); yy=y[idx]; pred=P.argmax(1)
    f1c=f1_score(yy,pred,average=None,labels=range(9),zero_division=0)
    rows.append(dict(set=name,n=len(idx),accuracy=(pred==yy).mean(),macro_f1=f1c.mean(),ece=ece(P,yy),
                     nll=float(-np.log(np.clip(P[np.arange(len(yy)),yy],1e-12,1)).mean()), **{f"f1_{c}":v for c,v in zip(CL,f1c)}))
    print(name, len(idx), round(rows[-1]["accuracy"],4), round(rows[-1]["macro_f1"],4), flush=True)
pd.DataFrame(rows).to_csv(os.path.join(art,"overfit_check.csv"),index=False); print(pd.DataFrame(rows).round(4).T)
