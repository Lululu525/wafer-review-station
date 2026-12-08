"""只允許 numpy / pandas 物件的安全版 pickle 讀取（避免下載來的 pickle 執行任意程式碼），並把舊版 pandas 路徑對應到新版。"""
import pickle, sys
import pandas as pd

ALLOWED_PREFIX = ("numpy", "pandas")
ALLOWED_BUILTINS = {("builtins", n) for n in ("object", "slice", "range", "complex", "frozenset", "set", "list", "dict", "tuple", "bytearray")}
ALLOWED_BUILTINS |= {("copy_reg", "_reconstructor"), ("copyreg", "_reconstructor"), ("__builtin__", "object"), ("_codecs", "encode")}

class SafeLegacyUnpickler(pickle.Unpickler):
    seen = set()
    def find_class(self, module, name):
        self.seen.add((module, name))
        if module == "copy_reg": module = "copyreg"
        if module == "__builtin__": module = "builtins"
        if (module, name) in ALLOWED_BUILTINS:
            return super().find_class(module, name)
        if not module.startswith(ALLOWED_PREFIX):
            raise pickle.UnpicklingError(f"blocked: {module}.{name}")
        if module.startswith("pandas.indexes"):
            module = module.replace("pandas.indexes", "pandas.core.indexes")
        if name in ("Int64Index", "UInt64Index", "Float64Index"):
            return pd.Index
        if module == "pandas.core.indexes.numeric":
            module = "pandas.core.indexes.base"
        try:
            return super().find_class(module, name)
        except (AttributeError, ModuleNotFoundError):
            from pandas.compat import pickle_compat as pc
            loc = pc._class_locations_map.get((module, name)) if hasattr(pc, "_class_locations_map") else None
            if loc:
                return super().find_class(*loc)
            raise

def load(path):
    with open(path, "rb") as f:
        return SafeLegacyUnpickler(f, encoding="latin1").load()

if __name__ == "__main__":
    import time; t = time.time()
    df = load(sys.argv[1])
    print(type(df), getattr(df, "shape", None), f"{time.time()-t:.0f}s")
    print(sorted(SafeLegacyUnpickler.seen))
    print(df.columns.tolist()); print(df.head(3)[[c for c in df.columns if c != "waferMap"]])
    df.to_pickle(sys.argv[2]); print("saved", sys.argv[2])
