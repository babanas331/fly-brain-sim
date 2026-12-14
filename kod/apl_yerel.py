"""Yerel, kademeli APL denemesi (deneysel, canlı dünyada KULLANILMIYOR).
Gerçek APL ateşleme yapmaz; etkinliği ve bastırması yereldir (Amin ve ark. 2020, eLife 9:e56954). Modelde ise APL
ateşleyen tek bir nöron gibi bütün hafıza devresine aynı bastırmayı yolluyor (123 Hz).
Burada: APL'in ateşlemeleri kapatılır; her beyin yarısındaki APL, hafıza hücresi (KC) sınıfı başına bir "bölge"ye ayrılır
(γ, α'β', αβ: farklı loblar). Bölge etkinliği = o sınıftaki KC'lerden APL'e gelen sinaps ağırlıklı ateşlemelerin süzülmüş toplamı.
Bastırma: APL->hedef bağlantısının ağırlığıyla, hedefin bölgesindeki etkinlik kadar (KC: kendi sınıfı; MBON: KC girdisinin
sınıf payları; diğerleri: APL'in KC girdisinin sınıf payları). Tek ayar: genel güç (kazanc), KC seyrekliğine göre seçilir.
Varsayımlar: APL'i sadece KC'ler sürer (Liu & Davis 2009), süzme zamanı TAU_APL."""
import numpy as np, pandas as pd, torch, os
from gpu_beyin import Beyin, BASE, DT

TAU_APL = 20.0   # ms (varsayım)


class BeyinYerelAPL(Beyin):
    def __init__(self, *args, kazanc=1.0, **kw):
        super().__init__(*args, **kw)
        a = self.a; N = self.N
        cls = a.set_index("bi").cell_class.reindex(range(N)).fillna("").values
        ty = a.set_index("bi").cell_type.reindex(range(N)).fillna("").values
        kcsin = np.full(N, -1)
        for c, on in enumerate(["KCg", "KCapbp", "KCab"]):
            kcsin[[i for i in range(N) if cls[i] == "Kenyon_Cell" and ty[i].startswith(on) and not (on == "KCab" and ty[i].startswith("KCapbp"))]] = c
        apl = np.sort(a.loc[a.cell_type == "APL", "bi"].values.astype(int)); self.apl = apl
        con = pd.read_parquet(os.path.join(BASE, "model", "Connectivity_783_duzeltilmis.parquet"))
        pre = con["Presynaptic_Index"].values; post = con["Postsynaptic_Index"].values; w = con["Excitatory x Connectivity"].values.astype(np.float64) * 0.275
        P = len(apl) * 3
        Win = np.zeros((P, N), np.float32)
        for i, ap in enumerate(apl):
            m = (post == ap) & (kcsin[pre] >= 0) & (w > 0)
            for k, ww in zip(pre[m], w[m]): Win[i * 3 + kcsin[k], k] += ww
        # MBON'ların KC girdisinin sınıf payları
        mbon = np.where(cls == "MBON")[0]; pay_mbon = {}
        for mb in mbon:
            m = (post == mb) & (kcsin[pre] >= 0)
            s = np.bincount(kcsin[pre[m]], weights=np.abs(w[m]), minlength=3); pay_mbon[mb] = s / s.sum() if s.sum() > 0 else np.ones(3) / 3
        Wout = np.zeros((N, P), np.float32)
        for i, ap in enumerate(apl):
            gp = Win[i * 3:(i + 1) * 3].sum(1); gp = gp / gp.sum()
            m = (pre == ap) & (w < 0)
            for j, ww in zip(post[m], w[m]):
                pay = np.eye(3)[kcsin[j]] if kcsin[j] >= 0 else pay_mbon.get(j, gp)
                Wout[j, i * 3:(i + 1) * 3] += ww * pay
        self.Win = torch.as_tensor(Win, device=self.dev); self.Wout = torch.as_tensor(Wout, device=self.dev)
        self.kazanc = kazanc
        self.x = torch.zeros(P, self.B, device=self.dev)
        # APL'in ateşlemeli çıkışını kapat
        rows = torch.repeat_interleave(torch.arange(N, device=self.dev), self.crow[1:] - self.crow[:-1])
        am = torch.zeros(N, dtype=torch.bool, device=self.dev); am[torch.as_tensor(apl, device=self.dev)] = True
        self.val[am[rows]] = 0.0
        del con

    def sifirla(self):
        super().sifirla()
        if hasattr(self, "x"): self.x.zero_()

    def _adim(self, sl, spk_out):
        super()._adim(sl, spk_out)
        self.x.mul_(1.0 - DT / TAU_APL).add_(self.Win @ spk_out.float())            # bölge girdisi (mV), süzülmüş
        A = torch.clamp(self.x, min=0.0) * (self.kazanc / TAU_APL)                  # "eşdeğer olay hızı" (1/ms)
        self.g.add_(torch.where(self.nr_once, (self.Wout @ A) * DT, 0.0))           # Wout < 0: bastırma (dinlenmedekilere işlemez)
