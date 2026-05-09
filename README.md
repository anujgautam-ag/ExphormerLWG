# Towards Efficient, Scalable and Expressive Graph Transformers

**CS 768 — Course Project, 2026**  
Department of Electrical Engineering, Indian Institute of Technology Bombay  
*Anuj Gautam · Harsh Sanjay Roniyar · Angad Singh*

---

## Overview

This repository contains the code and presentation for our CS 768 course project, which proposes two improvement designs over [Exphormer](https://arxiv.org/abs/2303.06147) (Shirzad et al., ICML 2023) — a sparse graph transformer based on Ramanujan expander overlays.

> *"No existing Graph Transformer simultaneously achieves efficiency, scalability, and expressivity. We design an architecture that jointly addresses all three."*

We identify and investigate two independent design choices that Exphormer leaves on the table:

| | Design 1 (this repo) | Design 2 (anonymous) |
|---|---|---|
| **Name** | Dynamic Exphormer | Parallel Attention Architecture |
| **Core idea** | Layer-wise expander resampling + topology comparison | PolyGAT + Vecformer Cross-Attention + Exphormer in parallel |
| **Code** | ✅ Available here | 🔒 Withheld for anonymity |
| **Key finding** | "How often" > "what" | SoTA on Actor & Cora without any PE |

---

## Design 1: Dynamic Exphormer

### Motivation

Exphormer fixes the expander overlay **once** at dataset-build time. Every transformer layer then reuses the same shortcut edges. We challenge two implicit design choices:

- **Pitch A — When to sample?** The paper samples once; we resample every layer and every forward pass.
- **Pitch C — What topology?** The paper uses a near-Ramanujan regular graph; we compare Watts-Strogatz, Barabási-Albert, and Erdős-Rényi overlays under the same sparsity budget.

### Key Results

**Pitch A: Receptive-field growth (no training needed)**

At 4 transformer layers on a Watts-Strogatz base graph ($n=2000$, $k=2$, expander degree 3):

| Setting | Nodes reached |
|---|---|
| Static (paper) | 38% |
| Dynamic (ours) | **49%** |

**+11 percentage points** — at zero parameter cost and ~7–10% per-epoch wall-clock overhead.

**Pitch A: Test-accuracy lift** (mean over 3 seeds)

| Dataset | Static | Dynamic | Δ |
|---|---|---|---|
| CIFAR10 | 74.4 | 75.3 | **+0.9** |
| MNIST | 98.5 | 98.7 | **+0.2** |
| PATTERN | 86.7 | 87.1 | **+0.4** |

**Pitch C: Topology comparison** (CIFAR10, static Exphormer)

| Topology | Spectral gap | Avg path | Clustering | CIFAR10 acc |
|---|---|---|---|---|
| Expander | 2.73 | 3.28 | 0.01 | 74.4% |
| Erdős-Rényi | 2.20 | 3.22 | 0.02 | 73.5% |
| Small-world | 0.67 | 3.88 | 0.34 | 72.9% |
| Scale-free | −0.31 | 2.96 | 0.06 | 71.4% |

**Combo:** Dynamic + small-world → **74.5%**, closing the gap to static + expander (74.4%).  
→ *"How often you resample matters more than what you sample from."*

### Three Takeaways

1. **The expander helps, but is not the bottleneck.** Erdős-Rényi closes most of the gap — "any sparse random overlay with short paths" captures most of the benefit. The Ramanujan property matters less than expected.

2. **Static reuse is the design lever left on the table.** Layer-wise rewiring adds 0 parameters, ~7–10% wall-clock overhead, and a consistent test-accuracy lift on every dataset tested.

3. **Resampling subsumes topology choice.** Dynamic + small-world matches static + expander. "How often" matters more than "what."

---

## Repository Structure
