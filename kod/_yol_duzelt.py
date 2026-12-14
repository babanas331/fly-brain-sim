import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
p = _os.path.join(_KOK, r"kod\dunya2.py")
lines = open(p, encoding="utf-8").read().split("\n")
for k, ln in enumerate(lines):
    if "ommatidia_id_map.npy" in ln:
        lines[k] = '    idmap = np.load(os.path.join(BASE, "venv3d", "Lib", "site-packages", "flygym_gymnasium", "data", "vision", "ommatidia_id_map.npy"))'
s = "\n".join(lines)
bad = [c for c in s if ord(c) < 32 and c not in "\n\t\r"]
print("kalan kontrol karakteri:", len(bad))
open(p, "w", encoding="utf-8").write(s)
