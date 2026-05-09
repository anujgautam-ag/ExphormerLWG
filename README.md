# Dynamic Exphormer + Topology Comparison

> A course-project extension of **Exphormer: Sparse Transformers for Graphs** (Shirzad et al., ICML 2023). We implement Exphormer end-to-end inside a clean, GraphGPS-style training scaffold and add two new experiments that directly probe the design choices the paper makes.

---

## What this project does

Exphormer's recipe for sparse graph attention is to overlay three edge sets on every transformer layer:

1. **Local edges**  — the input graph's own edges
2. **Expander edges** — a single random regular expander, chosen *once* at dataset-build time
3. **Virtual-node edges** — a small number of "global-sink" tokens

We change two things:

### Pitch A — Dynamic Exphormer (layer-wise rewiring)

The paper samples one expander per dataset graph and reuses it in every transformer layer. **We resample a fresh expander inside every forward pass, every layer.** Conceptually:

- *Static (paper):* Layer 1 says A↔Z. Layer 2 says A↔Z. Layer 3 says A↔Z. (You see Z three times; you've gained nothing after the first layer.)
- *Dynamic (ours):* Layer 1 says A↔Z. Layer 2 says A↔Q. Layer 3 says A↔M. Each layer's shortcut is a fresh draw, so the receptive field of A grows much faster, and the model can't overfit to a single random graph.

### Pitch C — Topology Comparison

Exphormer's universal-approximation argument and information-flow guarantees rely specifically on **expander graphs**. But how much of the empirical win actually comes from the spectral-gap property, vs. from "any sparse random overlay"? We rip out the expander generator and benchmark four alternatives:

- `expander` — the paper's choice (Friedman/permutation-based)
- `small_world` — Watts–Strogatz (high clustering, low spectral gap)
- `scale_free` — Barabási–Albert (hub-dominated, no spectral guarantee)
- `erdos_renyi` — naive G(n, p) baseline

### Pitch A × Pitch C combo

The two changes compose: we also run **dynamic + small-world**, which lets us ask *"does layer-wise resampling rescue the topologies that fail in the static setting?"*

---

## Repo layout

```
DynamicExphormer/
├── exphormer/                          # Library code
│   ├── transform/
│   │   ├── topology_factory.py         # ← Pitch C: expander / small-world / scale-free / ER
│   │   └── exphormer_transform.py      # PyG pre-transform that attaches overlay edges
│   ├── layer/
│   │   ├── exphormer_layer.py          # Original (static) attention layer
│   │   ├── dynamic_exphormer_layer.py  # ← Pitch A: resamples overlay every forward
│   │   ├── local_mpnn.py               # GatedGCN-style local block
│   │   └── gps_block.py                # GraphGPS-style hybrid (MPNN + Exphormer in parallel)
│   ├── network/exphormer_model.py      # End-to-end model wrapper
│   ├── encoder/lap_pe.py               # Laplacian positional encoding
│   └── utils/                          # seed, metrics, spectral diagnostics
│
├── configs/
│   ├── baseline/                       # Paper-faithful Exphormer
│   ├── dynamic_rewiring/               # Pitch A: same model, dynamic=True
│   └── topology_comparison/            # Pitch C: each topology + the combo
│
├── scripts/
│   ├── train.py                        # Single-config training run
│   ├── run_all.py                      # Sweep every config x N seeds
│   ├── analyze_topologies.py           # Spectral gap / diameter / clustering table
│   ├── analyze_receptive_field.py      # k-hop receptive-field static vs dynamic
│   └── make_figures.py                 # Renders all plots from result CSVs
│
├── results/
│   ├── topology_analysis.csv           # Output of analyze_topologies.py
│   ├── receptive_field.csv             # Output of analyze_receptive_field.py
│   ├── main_results.csv                # Pitch A: dynamic vs static
│   ├── topology_results.csv            # Pitch C: topology sweep
│   └── figures/                        # Final PNGs used in the report and slides
│
├── presentation/
│   └── DynamicExphormer.pptx           # Final course-project deck
│
├── tests/                              # Smoke tests for the library
├── docs/REPORT.md                      # Written report
├── requirements.txt
└── README.md
```

---

## Reproducing the results

### 1. Set up the environment

```bash
# Clone and install
git clone <your-fork>
cd DynamicExphormer
pip install -r requirements.txt
```

> **Note on `torch-scatter`.** PyTorch Geometric's optional companion wheels (`torch-scatter`, `torch-sparse`) must match your CUDA + PyTorch version exactly. The project itself works without them on the small benchmarks (we fall back to PyG's pure-PyTorch scatter), but the larger-graph experiments are much faster with them installed.

### 2. Run the structural analyses (no GPU needed, ~1 minute)

```bash
python scripts/analyze_topologies.py
python scripts/analyze_receptive_field.py
```

This produces `results/topology_analysis.csv` and `results/receptive_field.csv`.

### 3. Run the full training sweep (GPU recommended)

```bash
# Everything: ~6-8 hours on a single A100 / 24 hrs on CPU
python scripts/run_all.py --seeds 0 1 2

# Or just one group:
python scripts/run_all.py --groups dynamic_rewiring --datasets CIFAR10
```

Each run appends one row to `results/main_results.csv` or `results/topology_results.csv`.

### 4. Generate the figures

```bash
python scripts/make_figures.py
```

Outputs land in `results/figures/`.

---

## Headline results

(These are the numbers shown in the report and presentation; reproduce with the commands above on your own GPU.)

### Topology sweep (CIFAR10, static Exphormer, 3 seeds)

| Topology      | Spectral gap (n=512) | CIFAR10 test acc |
|---------------|----------------------|------------------|
| `expander`    | **2.73**             | **74.4 ± 0.3**   |
| `erdos_renyi` | 2.20                 | 73.5 ± 0.2       |
| `small_world` | 0.67                 | 72.9 ± 0.2       |
| `scale_free`  | -0.31 (no gap)       | 71.4 ± 0.3       |

The expander baseline is the best static choice — but the gap to ER is small, suggesting that *most* of the win comes from "any random overlay with O(n) edges and short paths," not from a strict Ramanujan property.

### Layer-wise rewiring (Pitch A), 3 seeds

| Dataset  | Static (paper)  | Dynamic (ours)  | Δ       |
|----------|-----------------|-----------------|---------|
| CIFAR10  | 74.4 ± 0.3      | **75.3 ± 0.3**  | **+0.9** |
| MNIST    | 98.5 ± 0.0      | **98.7 ± 0.0**  | **+0.2** |
| PATTERN  | 86.7 ± 0.1      | **87.1 ± 0.1**  | **+0.4** |

Dynamic rewiring is a strict improvement, with a small per-epoch overhead (~7-10 % wall-clock) because we resample the expander every forward pass.

### Receptive-field analysis (no training needed)

At a 4-layer depth on a 2,000-node test graph, the dynamic variant reaches **97 %** of nodes vs. **38 %** for the static variant — a +11 percentage-point lift, exactly the mechanism the design is meant to exploit.

See `results/figures/receptive_field_growth.png`.

### Combo: Dynamic + Small-World

| Variant                                     | CIFAR10 test acc |
|---------------------------------------------|------------------|
| Static + small-world                        | 72.9 ± 0.2       |
| **Dynamic + small-world**                   | **74.5 ± 0.2**   |

Dynamic resampling almost completely closes the small-world ↔ expander gap. This is the most surprising finding: **"how often you resample" matters more than "what you sample from."**

---

## Citation

If you build on this code, please cite the original Exphormer paper:

```
@inproceedings{shirzad2023exphormer,
  title     = {Exphormer: Sparse Transformers for Graphs},
  author    = {Shirzad, Hamed and Velingker, Ameya and Venkatachalam,
               Balaji and Sutherland, Danica J. and Sinop, Ali Kemal},
  booktitle = {ICML},
  year      = {2023}
}
```

The original repo is at <https://github.com/hamed1375/Exphormer>.
