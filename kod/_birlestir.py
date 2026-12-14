import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
p = _os.path.join(_KOK, r"kod\dunya2.py")
s = open(p, encoding="utf-8").read()
new = open(_os.path.join(_KOK, r"kod\_dongu_yeni.txt"), encoding="utf-8").read()
s = s.replace('con = pd.read_parquet(BASE + r"\\model\\Connectivity_783.parquet")',
              'con = pd.read_parquet(BASE + r"\\model\\Connectivity_783_duzeltilmis.parquet")  # deneysel kanıtla düzeltilmiş işaretler', 1)
s = s.replace('OUT = BASE + (r"\\sinek_dunya_gorme.mp4" if VISION else r"\\sinek_dunya_serbest.mp4")\n', '')
s = s.replace('motor_set = set(motor_all.tolist()); vis_set = set(VIS_B.tolist())',
              'motor_set = set(motor_all.tolist()); vis_set = set(VIS_B.tolist())\nVIS_SLOT = np.array([slot[b] for b in VIS_B], dtype=int)')
i = s.index("# ---------------------------------------------------------------- döngü")
s = s[:i] + new
open(p, "w", encoding="utf-8").write(s)
print("duzeltilmis" in s, "VIS_SLOT = " in s, "OUT =" in s)
