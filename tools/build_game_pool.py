"""產生遊戲用的晶圓池 game/wafers_pool.json：從測試集抽整批 lot，約 10,000 片。
每片：64×64 晶圓圖（2 bit 打包後 base64）、8×8 CAM、真實標籤 y、校正後機率前三名 p。
AI 判斷與機率直接取自 artifacts/predictions.csv（本專題 CNN 的實際輸出），CAM 用 ONNX 模型重算。"""
import base64, csv, json, random, sys
import numpy as np, onnxruntime as ort
ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
TARGET = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
C = ["none","Center","Donut","Edge-Loc","Edge-Ring","Loc","Near-full","Random","Scratch"]
maps = np.load(f"{ROOT}/artifacts/maps.npz")["maps"]
rows = list(csv.DictReader(open(f"{ROOT}/artifacts/predictions.csv")))
assert len(rows) == len(maps)
used = {l["lot"] for l in json.load(open(f"{ROOT}/game/wafers.json"))["lots"]}
bylot = {}
for i, r in enumerate(rows):
    if r["lot"] not in used: bylot.setdefault(r["lot"], []).append(i)
lots = sorted(bylot); random.Random(811).shuffle(lots)
pick, n = [], 0
for l in lots:
    if n >= TARGET: break
    pick.append(l); n += len(bylot[l])
sess = ort.InferenceSession(f"{ROOT}/artifacts/wafer_cnn.onnx"); W = np.load(f"{ROOT}/artifacts/cam_weights.npy")
def pack(m):
    v = m.reshape(-1, 4).astype(np.uint8)
    return base64.b64encode((v[:,0]<<6 | v[:,1]<<4 | v[:,2]<<2 | v[:,3]).tobytes()).decode()
out = []
for l in sorted(pick, key=lambda s: int(s[3:])):
    idx = sorted(bylot[l], key=lambda i: float(rows[i]["wafer_index"]))
    m64 = maps[idx]; x = np.stack([(m64 >= 1), (m64 == 2)], 1).astype(np.float32)
    _, feat = sess.run(None, {"x": x})
    ws = []
    for j, i in enumerate(idx):
        r = rows[i]; probs = np.array([float(r["p_" + c]) for c in C]); k = int(probs.argmax())
        cam = np.maximum(np.tensordot(W[k], feat[j], 1), 0); cam = (cam / (cam.max() + 1e-9) * 255).astype(np.uint8)
        top = probs.argsort()[::-1][:3]
        ws.append({"id": f'{l}-W{int(float(r["wafer_index"])):02d}', "m": pack(m64[j]), "cam": base64.b64encode(cam.tobytes()).decode(),
                   "y": C.index(r["label"]), "p": [[int(t), round(float(probs[t]), 4)] for t in top]})
    cnt = {}
    for w in ws:
        if w["y"]: cnt[w["y"]] = cnt.get(w["y"], 0) + 1
    dom = max(cnt.items(), key=lambda kv: kv[1]) if cnt else None
    out.append({"lot": l, "kind": "pool", **({"dom": dom[0]} if dom and dom[1] >= 8 and dom[0] != 6 else {}), "w": ws})
json.dump({"classes": C, "lots": out}, open(f"{ROOT}/game/wafers_pool.json", "w"), separators=(",", ":"))
print(len(out), "lots", sum(len(l["w"]) for l in out), "wafers;", sum(1 for l in out if "dom" in l), "lots with a dominant defect")
