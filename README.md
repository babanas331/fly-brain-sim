# Fly Brain: a whole fruit-fly brain driving a simulated body

**English** | [Türkçe](README.tr.md)

<p align="center"><img src="docs/fly-walking.gif" width="720" alt="The simulated fly moving in its world, with its brain activity on the right"></p>

<p align="center"><b>139,000 real neurons. One virtual fly. No scripted behaviour: it does only what its connectome says.</b></p>

## Why it's worth a look

- 🧠 **A whole brain, not a toy network.** It uses the complete adult fly connectome from FlyWire, which has about 15 million synapses, with a published spiking model.
- 🪰 **Closed loop.** The brain sees through real photoreceptor mapping, smells and tastes, and its descending neurons move a physics-simulated body that changes what it senses next.
- 🔬 **Measured fixes, with citations.** Every change to the model (excitatory loop scaling, noise level, giant-fibre gain, hunger) is backed by sweeps and matched to the literature.
- 🖥️ **Watch it live in a browser.** Place sugar, bitter food, water and wind, change hunger, poke the fly, and watch neurons fire.
- ⚡ **GPU brain.** A PyTorch reimplementation runs several brains at once, spike-for-spike identical to Brian2.

| Live world + live brain | 3D brain map |
|---|---|
| ![live](docs/fly-world.png) | ![map](docs/brain-map.png) |

This project simulates the **entire adult *Drosophila* brain**: about 139,000 neurons and 15 million connections from the FlyWire connectome. The brain drives a physics-simulated fly body in a small 3D world. Nothing is scripted: the fly walks, turns, eats or escapes only when its own neurons say so. You place sugar, bitter food, water and wind, or touch the fly, and watch the brain respond live in the browser. There is also a "neighbourhood" mode with several flies, each with its own brain, running on the GPU.

> Code comments and the UI are in Turkish.

## What's inside

| File | What it is |
|---|---|
| `sinek_beyin.html` | Self-contained page: an interactive 3D brain map (neuron groups with explanations) plus 7 recorded experiments |
| `canli.html` + `canli_sunucu.py` | **Live world** page and its local server (127.0.0.1:8765). Start/stop the simulation, place items, wind, hunger slider, "touch its belly" button |
| `mahalle.html` | Multi-fly neighbourhood view |
| `kod/dunya3.py` | Current single-fly live world (brain + body + senses) |
| `kod/mahalle.py`, `kod/gpu_beyin.py` | Multi-fly world. The brain is reimplemented in **PyTorch** on the GPU and gives spike-for-spike the same output as Brian2 with noise off (`kod/esitlik_*.py`) |
| `kod/simule.py`, `kod/hazirla.py` | Offline experiments and map data preparation |
| `kod/kablo_duzelt.py` | Fixes connection signs (excitatory/inhibitory) only where experimental neurotransmitter evidence is unambiguous |
| `kod/*_test.py`, `kod/saglik*.py` | Health checks, parameter sweeps, diagnostics |
| `ornek-deney/` | Interactive menu of experiments on the BANC connectome, with a guide and a sample session |
| `sonuc/` | Text/CSV results of the screens and tests |
| `sinek_dunya*.mp4` | Short recordings of the fly in the world |

## How it works

- **Brain model**: the leaky integrate-and-fire model of [Shiu et al. 2024](https://github.com/philshiu/Drosophila_brain_model) (FlyWire v783), run in **Brian2**. Threshold −45 mV, reset −52 mV, 2.2 ms refractory, 1.8 ms synaptic delay, weight = synapse count × 0.275 mV, 0.1 ms Euler steps.
- **Body and physics**: **NeuroMechFly** through **flygym** on **MuJoCo**. The eyes are real: 7,932 R1–6 photoreceptors are mapped to flygym's ommatidia.
- **Senses → neurons**: fruit odour → antennal ORNs (DM1/DM4/VA2) by side, carried by the wind; CO₂ → ORN_V; taste on contact; wind → Johnston's organ neurons; touch → ascending neurons measured on the BANC connectome; looming → LC4/LPLC2.
- **Neurons → body**: descending neurons are read out. DNp09, DNg100, DNg97 and DNb08 drive forward walking; DNa01/DNa02 drive turning; MDN backward; DNp01 (giant fibre) escape; feeding motor neurons eating.
- **Fixes, each backed by measurements**:
  - Excitatory antennal-lobe local neurons scaled ×0.15, to stop a runaway loop (the same fix as Minnick et al. 2026).
  - Membrane noise of 1.75 mV, so the fly moves on its own without fake feeding.
  - Giant-fibre inputs scaled ×0.15, so sound no longer triggers escape. This matches Lehnert 2013.
  - A hunger state that scales taste and smell gains (after Inagaki 2014, LeDue 2016, Root 2011).
- **Findings along the way**: this particular fly's wiring has a left-turning bias (the left hemisphere is about 13% more active). Touch is what most strongly drives walking. Odour and sugar alone do not make it walk.

## Setup

Python 3.11 with three separate virtual environments, because the packages conflict:
- `venv`: `brian2`, `numpy<2`, `pandas`, `pyarrow` (offline experiments)
- `venv3d`: `flygym` (gymnasium version), `numpy 2.0.x`, `brian2` (live world)
- `venvgpu`: `torch` with CUDA (multi-fly brain; about 280 MB of VRAM per fly set)

Data is **not** included because of its size. Download it into:
- `model/`: `Connectivity_783.parquet` and `Completeness_783.csv` from the Shiu et al. repository. Then run `kod/kablo_duzelt.py` to create `Connectivity_783_duzeltilmis.parquet`.
- `veri/neuron_annotations.tsv`: FlyWire v783 neuron annotations (Schlegel et al. 2024, flyconnectome/flywire_annotations).
- `veri/banc/`: BANC public release v888 (Brain And Nerve Cord connectome). The file list and sizes are in `veri/banc/dosyalar.txt`.
- `veri/door/`: DoOR odorant response database CSVs.

Run the live world with `python canli_sunucu.py`, then open http://127.0.0.1:8765/canli.html. Run simulations one at a time: parallel Brian2 runs deadlock on Cython cache locks.

## Credits

The connectome and model come from FlyWire (Dorkenwald et al. 2024, Schlegel et al. 2024), Shiu et al. 2024 (MIT, see `model/LICENSE`), BANC, NeuroMechFly/flygym and DoOR. All scientific credit goes to those authors. This repo is a hobby integration.

## License

MIT, see [LICENSE](LICENSE). `model/model.py` and `model/utils.py` are from Shiu et al. under their MIT license (`model/LICENSE`).
