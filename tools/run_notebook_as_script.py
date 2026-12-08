"""把 notebook 的 code cell 依序執行（略過 ! 開頭的 shell 行），用來在本機測試。"""
import json, sys
nb = json.load(open(sys.argv[1], encoding="utf-8"))
g = {"__name__": "__main__"}
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code": continue
    src = "".join(l for l in c["source"] if not l.lstrip().startswith("!"))
    print(f"\n===== cell {i} =====", flush=True)
    exec(compile(src, f"cell{i}", "exec"), g)
