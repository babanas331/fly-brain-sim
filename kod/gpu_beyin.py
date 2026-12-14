import os as _os
_KOK = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))  # proje kök klasörü
"""Ekran kartında (PyTorch) aynı sinek beyni: canlı dünyadaki Brian2 modelinin birebir karşılığı.
Aynı bağlantı haritası birden çok sinek için aynı anda hesaplanır (her sütun bir sinek).
Model (Shiu ve ark. 2024 + bizim düzeltmeler):
  dv/dt = (v0 - v + g)/t_mbr + sigma*sqrt(2/t_mbr)*xi,  dg/dt = -g/tau   (euler, dt = 0.1 ms, kırılma süresinde donuk)
  eşik -45 mV, sıfırlama -52 mV (g = 0), kırılma 2.2 ms, sinaps gecikmesi 1.8 ms, ağırlık = sinaps sayısı x 0.275 mV
  duyu girdisi: Poisson, her ateşleme v += 68.75 mV;  taban -70 mV
  koku merkezi ALLN uyarıcı çıkışı x0.15, dev lif (DNp01) girdileri x0.15
Brian2 ile birebir (tek nöronla doğrulandı, kod/esitlik_*.py): durum güncellemesi bir önceki adımın "dinlenmede değil"
bilgisini kullanır; dinlenmedeyken (ateşlemeden sonraki 21 adım) gelen sinaps ve duyu girdileri kaybolur.
Hız: sinaps gecikmesi 18 adım olduğundan, 18 adımlık bir bloktaki ateşlemelerin etkisi blok sonunda topluca hesaplanır
(sonuç aynı); 18 adımlık nöron güncellemesi ekran kartına tek seferde gönderilir (CUDA graph)."""
import os
import numpy as np, pandas as pd, torch

BASE = _KOK
DT = 0.1                    # ms
V0, VR, VTH, TM, TAU = -52.0, -52.0, -45.0, 20.0, 5.0
REF = 22                    # 2.2 ms / 0.1 ms
GECIKME = 18                # 1.8 ms / 0.1 ms
POISSON_MV = 68.75


def yukle(ln=0.15, gf=0.15):
    comp = pd.read_csv(os.path.join(BASE, "model", "Completeness_783.csv"), index_col=0)
    con = pd.read_parquet(os.path.join(BASE, "model", "Connectivity_783_duzeltilmis.parquet"))
    a = pd.read_csv(os.path.join(BASE, "veri", "neuron_annotations.tsv"), sep="\t", low_memory=False)
    id2i = {int(r): i for i, r in enumerate(comp.index.values)}
    a = a[a.root_id.isin(id2i.keys())].copy(); a["bi"] = a.root_id.map(id2i).astype(int)
    N = len(comp)
    pre = con["Presynaptic_Index"].values.astype(np.int64); post = con["Postsynaptic_Index"].values.astype(np.int64)
    w = con["Excitatory x Connectivity"].values.astype(np.float64)
    alln = np.zeros(N, bool); alln[a.loc[a.cell_class == "ALLN", "bi"].values] = True
    w[alln[pre] & (w > 0)] *= ln
    w[np.isin(post, a.loc[a.cell_type == "DNp01", "bi"].values)] *= gf
    return N, pre, post, w * 0.275, a


class Beyin:
    def __init__(self, n_sinek=1, sigma=1.75, ln=0.15, gf=0.15, cihaz="cuda", tohum=0, graf=True):
        self.N, pre, post, w, self.a = yukle(ln, gf)
        self.B = n_sinek; self.dev = torch.device(cihaz)
        # olay tabanlı: her nöronun çıkış bağlantıları art arda (CSR, satır = gönderen nöron)
        ix = torch.from_numpy(np.vstack([pre, post]))
        W = torch.sparse_coo_tensor(ix, torch.from_numpy(w.astype(np.float32)), (self.N, self.N)).coalesce().to_sparse_csr()
        self.crow = W.crow_indices().to(self.dev); self.col = W.col_indices().to(self.dev); self.val = W.values().to(self.dev)
        del W, ix
        self.sigma = sigma; self.graf_acik = graf and self.dev.type == "cuda"; self.graf = None
        torch.manual_seed(tohum); torch.cuda.manual_seed(tohum)
        N, B, d = self.N, self.B, self.dev
        self.v = torch.empty(N, B, device=d); self.g = torch.empty(N, B, device=d)
        self.rc = torch.empty(N, B, dtype=torch.int16, device=d)
        self.buf = torch.empty(GECIKME, N, B, device=d)
        self.nr_once = torch.empty(N, B, dtype=torch.bool, device=d)    # bir önceki adımın "dinlenmede değil" bilgisi
        self.spk_blk = torch.zeros(GECIKME, N, B, dtype=torch.bool, device=d)
        self.cnt = torch.zeros(N, B, dtype=torch.int32, device=d)
        self.girdi_ix = torch.zeros(0, dtype=torch.long, device=d)
        self.girdi_p = torch.zeros(0, B, device=d)
        self.sifirla()

    def sifirla(self):
        self.v.fill_(V0); self.g.zero_(); self.rc.zero_(); self.buf.zero_(); self.nr_once.fill_(True)
        self.k = 0; self.t = 0.0

    def girdi(self, noronlar, hizlar_hz):
        """noronlar: (M,) nöron numaraları; hizlar_hz: (M,) ya da (M, B) Poisson hızları (Hz)."""
        r = np.asarray(hizlar_hz, dtype=np.float32)
        if r.ndim == 1: r = np.repeat(r[:, None], self.B, 1)
        ix = np.asarray(noronlar, dtype=np.int64)
        if len(ix) == len(self.girdi_ix) and torch.equal(self.girdi_ix.cpu(), torch.from_numpy(ix)):
            self.girdi_p.copy_(torch.from_numpy(r * DT / 1000.0))      # aynı nöronlar: yerinde (graf geçerli kalır)
        else:
            self.girdi_ix = torch.as_tensor(ix, device=self.dev)
            self.girdi_p = torch.as_tensor(r * DT / 1000.0, device=self.dev)
            self.graf = None

    # ---- tek adım (yerinde işlemler; hem doğrudan hem graf içinde kullanılır)
    def _adim(self, sl, spk_out):
        v, g, rc = self.v, self.g, self.rc
        upd = self.nr_once
        dv = (V0 - v + g) * (DT / TM)
        if self.sigma > 0: dv += (self.sigma * (2 * DT / TM) ** 0.5) * torch.randn(v.shape, device=self.dev)
        dg = g * (DT / TAU)
        v.add_(torch.where(upd, dv, 0.0)); g.sub_(torch.where(upd, dg, 0.0))
        v.clamp_(min=-70.0)                              # Brian2: after_groups
        nr = rc == 0
        spk = nr & (v > VTH)
        acik = nr & ~spk
        g.add_(torch.where(acik, self.buf[sl], 0.0))     # 1.8 ms önce ateşleyenlerin etkisi
        self.buf[sl].zero_()
        if len(self.girdi_ix):
            ates = torch.rand(self.girdi_p.shape, device=self.dev) < self.girdi_p
            v.index_add_(0, self.girdi_ix, ates.float() * POISSON_MV * acik[self.girdi_ix])
        v.masked_fill_(spk, VR); g.masked_fill_(spk, 0.0)
        rc.sub_(nr.logical_not().to(torch.int16)); rc.masked_fill_(spk, REF - 1)
        self.nr_once.copy_(acik)
        spk_out.copy_(spk)
        self.cnt.add_(spk.int())

    # ---- bloktaki ateşlemelerin 18 adım sonraki etkisini topluca yaz
    def _yay(self, J, k0):
        jj, pi, bi = torch.nonzero(self.spk_blk[:J], as_tuple=True)
        if len(pi) == 0: return
        st = self.crow[pi]; ln = self.crow[pi + 1] - st
        tot = int(ln.sum())
        if tot == 0: return
        rep = torch.repeat_interleave(torch.arange(len(pi), device=self.dev), ln, output_size=tot)
        bas = torch.cumsum(ln, 0) - ln
        e = st[rep] + (torch.arange(tot, device=self.dev) - bas[rep])
        slot = (k0 + jj[rep]) % GECIKME
        flat = (slot * self.N + self.col[e]) * self.B + bi[rep]
        self.buf.view(-1).index_add_(0, flat, self.val[e])

    def _yakala(self):
        """18 adımlık bloğu tek graf olarak kaydet (durum korunur)."""
        yedek = [t.clone() for t in (self.v, self.g, self.rc, self.buf, self.nr_once, self.spk_blk, self.cnt)]
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for j in range(GECIKME): self._adim(j, self.spk_blk[j])      # ısınma
        torch.cuda.current_stream().wait_stream(s)
        self.graf = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graf):
            for j in range(GECIKME): self._adim(j, self.spk_blk[j])
        for t, y in zip((self.v, self.g, self.rc, self.buf, self.nr_once, self.spk_blk, self.cnt), yedek): t.copy_(y)

    @torch.no_grad()
    def calis(self, ms):
        """ms kadar çalıştır; her nöronun her sinekteki ateşleme sayısını döndür (B, N) numpy."""
        n = int(round(ms / DT)); self.cnt.zero_()
        while n > 0:
            k0 = self.k; j0 = k0 % GECIKME
            if self.graf_acik and j0 == 0 and n >= GECIKME:
                if self.graf is None: self._yakala()
                self.graf.replay(); J = GECIKME
            else:
                J = min(n, GECIKME - j0)
                for j in range(J): self._adim((k0 + j) % GECIKME, self.spk_blk[j])
            self._yay(J, k0)
            self.k += J; n -= J
        self.t += ms
        return self.cnt.T.cpu().numpy()

    def sec(self, maske):
        return np.sort(self.a.loc[maske, "bi"].values.astype(int))
