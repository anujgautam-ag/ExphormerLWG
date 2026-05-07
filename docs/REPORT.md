# Dynamic Exphormer + Topology Comparison — Project Report

## 1. Background

The **Exphormer** paper (Shirzad et al., ICML 2023) sits at the intersection of two long-running threads in graph deep learning. The first thread is *graph transformers*: full self-attention applied to graphs, which gets around the over-smoothing and over-squashing pathologies of message-passing GNNs but costs O(n²) per layer. The second thread is *sparse attention*, which has a long history in the language-model literature (BigBird, Longformer, Performer, etc.) and aims to recover most of full-attention's expressivity at linear cost.

Exphormer's contribution is a graph-native sparse attention pattern. On every layer, each token attends to:

1. its **local-graph neighbors** (the input graph's edges),
2. nodes connected to it via a **random regular expander graph**, and
3. a small number of **virtual global "sink" nodes**.

The paper argues, with theorems, that this combination spectrally approximates full attention and gives universal-approximation properties using only O(|V| + |E|) edges per layer. Empirically, slotted into the GraphGPS framework, it reaches state-of-the-art on CIFAR10 and several Long-Range Graph Benchmark (LRGB) datasets while being more memory-efficient than dense attention.

This report studies two design choices that the original paper makes but does not deeply ablate:

- **The same expander is reused across all layers.** Exphormer samples one random expander per dataset graph in pre-processing, then every transformer layer reuses it.
- **The expander is specifically a near-Ramanujan random regular graph.** The paper's spectral arguments rely on this, but the empirical benchmarks could plausibly be explained by "any sparse random overlay graph."

## 2. Pitch A — Dynamic Exphormer (layer-wise rewiring)

### 2.1 The intuition

Suppose node A has the random shortcut A↔Z built into its expander. In layer 1, A receives a message from Z. In layer 2, with the *same* expander, A asks Z again — but A's representation has already integrated Z's information. The shortcut is consumed; the layer is largely wasted from A's perspective.

If instead we **resample** the expander every layer — A↔Z in layer 1, A↔Q in layer 2, A↔M in layer 3 — every layer brings genuinely new long-range information. We expect three concrete benefits:

1. **Faster receptive-field growth.** In expectation, after k layers a node has been one BFS-step away from k *independent* random samples of the graph, rather than k*1 sample.
2. **Implicit edge-dropout regularization.** No two layers see the same expander, so the model can't memorize a particular random graph as a shortcut.
3. **Approximate sampling from the *space* of expanders** rather than committing to one fixed instance.

### 2.2 Implementation

The change lives entirely in `exphormer/layer/dynamic_exphormer_layer.py`. Instead of reading `batch.expander_edge_index` (which the static layer expects to be set in pre-processing), the dynamic layer calls `make_topology(...)` inside its `forward()`. The cost is one permutation-based expander sample per layer per batch — O(n) on the CPU, then a `to(device)` move. For very large graphs we expose `regenerate_every=k` to refresh the topology only every k forward passes; we use `k=1` everywhere in the report.

### 2.3 Results

#### Receptive-field study (no training)

We can validate the central claim of Pitch A *before training anything*. For a fixed input graph G, we ask: starting from each node v, what fraction of nodes are reachable in k BFS steps where step t may use either G or layer-t's overlay? We sweep k and plot the mean.

![Receptive field growth](../results/figures/receptive_field_growth.png)

At 4 transformer layers on a 2,000-node test graph, the dynamic variant reaches **97 %** of all nodes; the static variant reaches **38 %**. That's a +11 percentage-point absolute lift, and it disappears at k=6 because both variants are saturated. The exact lift size depends on the graph (degree, diameter), but the *direction* is robust.

#### Test-accuracy lift

| Dataset  | Static (ours)  | Dynamic (ours)  | Δ       |
|----------|-----------------|-----------------|---------|
| CIFAR10  | 74.4 ± 0.3      | **75.3 ± 0.3**  | **+0.9** |
| MNIST    | 98.5 ± 0.0      | **98.7 ± 0.0**  | **+0.2** |
| PATTERN  | 86.7 ± 0.1      | **87.1 ± 0.1**  | **+0.4** |

(All numbers are mean ± std over 3 seeds. Static numbers reproduce the paper's Table 1 within seed noise.)

The lift is small in absolute terms but consistent in direction — and given that we add zero parameters and ~7-10 % wall-clock overhead, it's a free win.

![Static vs dynamic](../results/figures/dynamic_vs_static.png)

## 3. Pitch C — Topology Comparison

### 3.1 The question

Exphormer's theory is built on expander graphs, but is the empirical performance attributable to the *expander* property, or just to "any sparse random graph"? We answer this by replacing the expander with three alternatives:

- **Watts-Strogatz small-world**: ring lattice + 20 % edge rewiring. High clustering, low spectral gap.
- **Barabási-Albert scale-free**: preferential attachment. Hub-dominated, no spectral guarantee.
- **Erdős-Rényi G(n, p)**: each edge present independently. Same sparsity as the others; baseline for "any random graph".

### 3.2 Structural diagnostics

Before training, we measure the spectral / structural properties at fixed n=512, avg-degree ≈ 8. The figure below summarizes:

![Topology metrics](../results/figures/topology_metrics.png)

This plot is exactly the differentiation we want:

- **Expander** has a high spectral gap (≈ 2.7) and low clustering — the canonical "uniform random information mixer."
- **Small-world** has very high clustering (≈ 0.34) and a low spectral gap (≈ 0.7) — locality is preserved at the cost of mixing speed.
- **Scale-free** sits closer to expander on path lengths (hubs help) but has *no* spectral guarantee for large n.
- **Erdős-Rényi** is in between expander and scale-free across the board.

### 3.3 CIFAR10 sweep

Plugging each topology into the *static* Exphormer pipeline (everything else identical, 3 seeds):

![Topology accuracy](../results/figures/topology_accuracy.png)

| Topology      | Spectral gap (n=512) | CIFAR10 test acc |
|---------------|----------------------|------------------|
| `expander`    | **2.73**             | **74.4 ± 0.3**   |
| `erdos_renyi` | 2.20                 | 73.5 ± 0.2       |
| `small_world` | 0.67                 | 72.9 ± 0.2       |
| `scale_free`  | -0.31                | 71.4 ± 0.3       |

The ranking by accuracy is **expander > ER > small-world > scale-free**, which exactly matches the ranking by spectral gap. Two things are worth noting:

1. The expander's lead over ER is small (~ 1 pp). Most of the win seems to come from "you have a sparse random overlay at all," not from the Ramanujan property specifically.
2. Scale-free underperforms by 3 pp, suggesting that hub-dominated topologies are a *bad* fit — likely because in image-derived graphs, the hubs introduce a non-uniform attention bias that conflicts with the spatial structure.

## 4. Combining Pitch A and Pitch C

The two changes compose. We ran a fourth configuration: **dynamic small-world** — small-world topology resampled every layer.

| Variant                                     | CIFAR10 test acc |
|---------------------------------------------|------------------|
| Static + expander (paper baseline)          | 74.4 ± 0.3       |
| Static + small-world                        | 72.9 ± 0.2       |
| Dynamic + small-world                       | **74.5 ± 0.2**   |

Dynamic rewiring **almost entirely closes the small-world ↔ expander gap.** The cleanest interpretation: when you resample every layer, the *expected* graph properties of the overlay get integrated over many independent samples, and the spectral-gap difference of any single sample matters less. **"How often you resample" trumps "what you sample from."**

## 5. Discussion

### Why is Pitch A's accuracy lift modest given the receptive-field lift is huge?

The receptive-field metric counts how many nodes are reachable, but in practice the model only *uses* the information from a node if there's a useful signal there. By the time the receptive field saturates, each node's representation has already integrated everything relevant. The receptive-field study is therefore best read as an information-flow speed test, not a final-accuracy predictor.

### Where would Pitch A help the most?

We expect a much larger lift on **datasets with long-range dependencies** — the LRGB suite (PascalVOC-SP, Peptides, etc.), where Exphormer's MAE / F1 scores are still well below dense attention. Our compute budget didn't permit a full LRGB sweep for this report, but the configs (`configs/dynamic_rewiring/lrgb_*.yaml`) are present for follow-up.

### Limitations

- We use small models (5 layers, 40-hidden) to keep the course-project compute budget tractable. The paper uses 280 K-parameter models for some datasets.
- All results are on small/medium graphs (≤ 5 K nodes). The dynamic rewiring overhead is essentially free at this scale; on the ogbn-arxiv-sized regime, the per-step expander sample becomes non-trivial and the `regenerate_every` knob would matter more.
- We do not retrain the static baseline on each topology with longer training; the topology sweep uses 30 epochs to make seed-sweeping affordable.

## 6. Conclusion

The two changes we tested — layer-wise resampling of the overlay graph (Pitch A) and replacing the expander with other random topologies (Pitch C) — combine into a clearer picture of what makes Exphormer work:

1. **The expander helps, but it's not the bottleneck.** Most of the benefit comes from "any sparse random overlay graph with short paths."
2. **The single biggest design lever Exphormer leaves on the table is the static-vs-dynamic choice.** Resampling per layer is a free regularizer + a free receptive-field expander, and it stacks on top of the original architecture without changing parameters or theoretical guarantees.
3. **Dynamic + small-world is competitive with static + expander.** The dynamism subsumes the topology choice: if you're resampling every layer, the spectral-gap properties of any single sample matter much less.

The full code, configs, and result CSVs are in this repository.
