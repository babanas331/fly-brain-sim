"""Sinek mahallesi: birden çok sineğin vücudu aynı fizik dünyasında.
- Her sinek flygym HybridTurningFly (tek sinekli dünyadaki yürüme kontrolcüsünün aynısı, sineğe gömülü hali).
- Hız: her adımın başındaki gözlem yeniden hesaplanmaz, bir önceki adımın sonundaki gözlem kullanılır
  (tek sinekte birebir aynı sonuç: kod/hizli_kontrol_test.py). Aksi halde her sinek tüm fiziği baştan hesaplatıyordu.
- Sinekler arası çarpışma: flygym'de sinek parçaları sadece zemin/kendi bacaklarıyla çarpışır; burada her sineğe
  bir bit verilir, gövde + bacakların kalın kısımları sadece BAŞKA sineklerle çarpışır (ayak uçları hariç: yapışma).
- Dünya nesneleri (şeker/acı/su diskleri, çatı) sadece görseldir: flygym her arena geometrisini bacaklar için zemin
  sayıyordu; adlarında "sensor" geçen geometriler zemin sayılmaz (flygym fly.init_floor_contacts)."""
import numpy as np
from flygym_gymnasium import Simulation, Fly
from flygym_gymnasium.examples.locomotion.turning_fly import HybridTurningFly

LEGS = ["LF", "LM", "LH", "RF", "RM", "RH"]
CSP = [f"{l}{s}" for l in LEGS for s in ["Tibia", "Tarsus1", "Tarsus2", "Tarsus3", "Tarsus4", "Tarsus5"]]
CARPISAN = ["Thorax", "A1A2", "A3", "A4", "A5", "A6", "Head", "LWing", "RWing"] + \
           [f"{l}{s}" for l in LEGS for s in ["Coxa", "Femur", "Tibia"]]


class _Onbellek(Fly):
    """HybridTurningFly.pre_step içindeki get_observation çağrısını önbellekten karşılar.
    HIZLI_GOZLEM: flygym Fly.get_observation ile birebir aynı hesap, ama dm_control'ün her okumadaki isim arama/
    doğrulama yükü yerine önceden hazırlanmış dizinlerle doğrudan okuma (kod/hizli_gozlem_test.py ile doğrulandı)."""
    _onbellek = None
    _kullan = False
    _dz = None
    HIZLI_GOZLEM = True
    ILERI_HESAP = False     # False (kod/ileri_hesap_test.py: %30 hızlı, yürüme hızı aynı, hata yok): adım sonrası fazladan mj_forward yapılmaz (temas/tork sensörleri 0,1 ms geriden gelir)

    def get_observation(self, sim):
        if self._kullan and self._onbellek is not None:
            return self._onbellek
        obs = self._hizli_gozlem(sim) if self.HIZLI_GOZLEM else super().get_observation(sim)
        self._onbellek = obs
        return obs

    def _dizinler(self, physics):
        m = physics.model
        def sens(elems):
            ids = np.atleast_1d(physics.bind(elems).element_id)
            return np.concatenate([np.arange(m.sensor_adr[i], m.sensor_adr[i] + m.sensor_dim[i]) for i in ids])
        bodies = np.array([m.name2id(n, "body") for n in self.contact_sensor_placements])
        self._dz = dict(act=sens(self._actuated_joint_sensors), nonact=sens(self._non_actuated_joint_sensors) if len(self._non_actuated_joint_sensors) else np.zeros(0, int),
                        bs=[sens(self._body_sensors[k]) for k in range(7)], ee=sens(self._end_effector_sensors), bodies=bodies)
        lut = np.zeros(m.ngeom, bool); lut[self._adhesion_actuator_geom_id] = True    # yapışma geometrisi mi? (np.isin ile aynı)
        self._dz["yap"] = lut

    def _hizli_gozlem(self, sim):
        from scipy.spatial.transform import Rotation as R
        physics = sim.physics
        if physics.is_dirty and self.ILERI_HESAP:   # flygym'de ilk bind okuması bunu tetikler
            physics.forward()
        if self._dz is None: self._dizinler(physics)
        dz = self._dz; sd = physics.data.sensordata
        nact = len(self.actuated_joints)
        joint_obs = np.zeros((3, len(self.monitored_joints)))
        a = sd[dz["act"]]
        for i in range(nact):
            joint_obs[:3, i] = a[i * 3: i * 3 + 3]
        na = sd[dz["nonact"]]
        for i in range(len(self.monitored_joints) - nact):
            b = i * 5
            joint_obs[:3, nact + i] = [*na[b: b + 2], np.linalg.norm(na[b + 1: b + 5])]
        joint_obs[2, :] *= 1e-9
        joint_obs = joint_obs[:, self._monitored_joint_order]
        cart_pos = sd[dz["bs"][0]]; cart_vel = sd[dz["bs"][1]]; quat = sd[dz["bs"][2]]
        ang_pos = R.from_quat(quat[[1, 2, 3, 0]]).as_euler("ZYX")
        ang_vel = sd[dz["bs"][3]]
        fly_pos = np.array([cart_pos, cart_vel, ang_pos, ang_vel])
        self.last_obs["rot"] = ang_pos; self.last_obs["pos"] = cart_pos
        contact_forces = physics.data.cfrc_ext[dz["bodies"]][:, 3:].copy()
        if self.enable_adhesion:
            contactid_normal = {}
            self._active_adhesion = np.zeros(self.n_legs, dtype=bool)
            con = physics.data.contact
            g1, g2, ex = con.geom1, con.geom2, con.exclude
            ag = self._adhesion_actuator_geom_id
            hit = np.nonzero((dz["yap"][g1] | dz["yap"][g2]) & (ex == 0))[0]
            for c in hit:                         # flygym ile aynı sıra: önce geom1, sonra geom2
                for g in (g1[c], g2[c]):
                    id_ = np.where(ag == g)
                    if len(id_[0]) > 0:
                        csid = self._adhesion_bodies_with_contact_sensors[id_][0]
                        contactid_normal.setdefault(csid, []).append(con.frame[c][:3])
                        self._active_adhesion[id_] = True
            for csid, normal in contactid_normal.items():
                adh = self._adhesion_bodies_with_contact_sensors == csid
                if self._last_adhesion[adh] > 0:
                    if len(np.shape(normal)) > 1:
                        normal = np.mean(normal, axis=0)
                    contact_forces[csid, :] -= self.adhesion_force * normal
        self.last_obs["contact_forces"] = contact_forces
        self.last_obs["contact_pos"] = physics.data.xpos[dz["bodies"]].copy().T
        ee_pos = sd[dz["ee"]].copy().reshape((self.n_legs, 3))
        orientation_vec = sd[dz["bs"][4]].copy()
        cardinal_vectors = [sd[dz["bs"][4]].copy(), sd[dz["bs"][5]].copy(), sd[dz["bs"][6]].copy()]
        obs = {"joints": joint_obs.astype(np.float32), "fly": fly_pos.astype(np.float32),
               "contact_forces": contact_forces.astype(np.float32), "end_effectors": ee_pos.astype(np.float32),
               "fly_orientation": orientation_vec.astype(np.float32), "cardinal_vectors": np.array(cardinal_vectors).astype(np.float32)}
        if self.enable_vision:
            self._update_vision(sim)
            obs["vision"] = self._curr_visual_input
        return obs


class MahalleSinegi(HybridTurningFly, _Onbellek):
    def pre_step(self, action, sim):
        self._kullan = True
        try:
            return super().pre_step(action, sim)
        finally:
            self._kullan = False

    def reset(self, sim, **kw):
        self._onbellek = None
        return super().reset(sim, **kw)


def sinekler_kur(konumlar, yonler=None, goz=True):
    """konumlar: [(x, y), ...] mm; yonler: [derece, ...]. Sinekler arası çarpışma bitleriyle."""
    fl = []
    for i, (x, y) in enumerate(konumlar):
        yaw = np.radians((yonler or [0] * len(konumlar))[i])
        f = MahalleSinegi(name=f"sinek{i+1}", spawn_pos=(x, y, 0.2), spawn_orientation=(0, 0, yaw),
                          contact_sensor_placements=CSP, enable_adhesion=True, draw_adhesion=False,
                          enable_vision=goz, vision_refresh_rate=50, seed=i)
        bit = 1 << (4 + i)                      # 1-8 bitleri dünyaya ayrılmış
        digerleri = sum(1 << (4 + j) for j in range(len(konumlar)) if j != i)
        for g in f.model.find_all("geom"):
            if g.name in CARPISAN:
                g.contype = bit; g.conaffinity = digerleri
        fl.append(f)
    return fl
