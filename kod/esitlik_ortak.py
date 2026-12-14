"""Brian2 ile ekran kartı beynini birebir karşılaştırmak için ortak, sabit girdi: şeker nöronlarına önceden üretilmiş ateşlemeler (gürültü yok)."""
import numpy as np
def girdi_ates(n_noron, hz=150, ms=500, tohum=7):
    rng = np.random.default_rng(tohum); steps = int(ms / 0.1)
    m = rng.random((steps, n_noron)) < hz * 0.1 / 1000
    st, ix = np.nonzero(m)
    return st, ix          # adım numarası, nöron sırası
