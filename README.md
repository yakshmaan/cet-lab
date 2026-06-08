# Constitutive Edge Theory (CET)
### A Novel Framework for Financial Contagion via Mediator-Dependent Credit Relationships

> *"In existing models, bilateral credit relationships exist independently. In reality, they exist because of shared third parties. When those third parties fail, the relationships dissolve — before any formal default occurs."*

---

## The Core Idea

Every major financial contagion model — Eisenberg-Noe (2001), DebtRank (2012), Gai-Kapadia (2010) — treats bilateral credit relationships as intrinsic. Bank A has a credit line to Bank B. If A defaults, B takes a loss. The model propagates from there.

**This is incomplete.**

In real interbank markets, bilateral credit lines are not just bilateral. Bank A extends credit to Bank B *partly because* Bank C — a shared trusted counterparty — implicitly validates the relationship. When C weakens, the A–B credit line doesn't wait for a formal default. It dissolves immediately, because the **constitutive condition** for the relationship no longer holds.

This creates a second-order contagion channel that existing models are blind to. This repository formalizes it.

---

## The Mathematical Framework

### The Constitutive Edge Operator Ψ

For any bilateral relationship between institutions *i* and *j*, define the **mediator set** M(i,j) as the set of institutions that constitutively support that relationship.

The constitutive edge weight is:

```
Ψ_ij(t) = Σ_{k ∈ M(i,j)} α_k · h_k(t)
```

Where:
- `h_k(t) ∈ [0,1]` is the health score of mediating institution k at time t
- `α_k` is the fractional constitutive contribution of mediator k
- `Σ α_k = 1` across all mediators for edge (i,j)

### Full Edge Weight

```
W_ij(t) = β · h_i(t) · h_j(t)  +  (1 - β) · Ψ_ij(t)
```

Where `β ∈ [0,1]` is the **direct relationship coefficient**:
- `β = 1` → pure bilateral model → reduces exactly to Eisenberg-Noe
- `β = 0` → purely constitutive → exists only because of mediators
- `β ∈ (0,1)` → the realistic general case

### Fragility Index

```
F_ij(t) = 1 - Ψ_ij(t)
```

A continuous early warning signal for each bilateral relationship, updated in real time as mediator health changes — **before any formal default occurs.**

### Cascade Dynamics

```
L_i(t) = mean_{j ≠ i} [ W_ij(t) · c_ij ]

if L_i(t) < θ_i:
    h_i(t+1) = h_i(t) · (L_i(t) / θ_i)
```

Continuous degradation, not binary snap. Health degrades proportionally when liquidity falls below threshold, feeding back through Ψ to degrade all edges that institution mediates.

---

## Empirical Result — 2008 Financial Crisis

Using real FRED data (TED spread, VIX, Baa/Treasury credit spread) calibrated to a K4 network of JPMorgan, Goldman Sachs, Lehman Brothers, and Bear Stearns:

| Result | Finding |
|--------|---------|
| First detection | Constitutive fragility acceleration detected **February 4, 2007** |
| Lead time vs Bear Stearns | **404 days** before Bear's emergency rescue |
| Lead time vs Lehman | **589 days** before Lehman's Chapter 11 filing |
| Pre-Lehman acceleration gap | Constitutive +5.94%/wk vs E-N +4.30%/wk **(+38% faster)** |

Eisenberg-Noe has no mechanism to produce the February 2007 signal. The constitutive channel — mediator stress dissolving bilateral relationships before formal default — is the source of this lead time.

---

## What This Model Can Do That Existing Models Cannot

**1. Predict contagion before default**
Fragility index F_ij(t) degrades continuously as mediators weaken — weeks or months before any formal default event.

**2. Explain cascade speed**
In 2008, the system collapsed in ~72 hours after Lehman's filing. Sequential chain models predict much slower propagation. Constitutive edge dissolution produces simultaneous multilateral withdrawal — matching the historical speed.

**3. Identify the actually dangerous nodes**
Systemic danger = mediator centrality, not just balance sheet size. A mid-size institution mediating many bilateral relationships is more dangerous than a large one with high direct exposure but low mediator centrality.

**4. Design resilience, not just measure risk**
Prescriptive implication: bilateral credit relationships above a systemic threshold should have redundant constitutive mediators — biconnected in the constitutive graph, not just the exposure graph.

---

## Repository Structure

```
cet-lab/
├── fragility_dashboard.py      K4 network simulator, Psi operator,
│                               cascade engine, phase transition analysis
│
├── calibration_2008_v3.py      Real FRED data pipeline, 2008 calibration,
│                               rate-of-change analysis, 5-panel dashboard
│
├── outputs/
│   ├── fragility_dashboard.png Figure 1 — fragility index dashboard
│   └── calibration_2008.png    Figure 2 — 2008 empirical calibration
│
└── README.md                   This file
```

---

## How to Run

```bash
# Clone
git clone https://github.com/yakshmaan/cet-lab.git
cd cet-lab

# Set up environment
python3.11 -m venv venv
source venv/bin/activate
pip install numpy pandas matplotlib fredapi

# Run fragility dashboard (synthetic K4 network)
python3 fragility_dashboard.py

# Run 2008 empirical calibration (requires FRED API key)
# Get a free key at: https://fred.stlouisfed.org/docs/api/api_key.html
# Set FRED_API_KEY in calibration_2008_v3.py
python3 calibration_2008_v3.py
```

---

## Comparison to Existing Literature

| Model | Contagion channel | Pre-default signal | Mediator structure |
|-------|------------------|-------------------|-------------------|
| Eisenberg-Noe (2001) | Direct bilateral loss | None | None |
| DebtRank (2012) | Bilateral + feedback centrality | None | None |
| Gai-Kapadia (2010) | Liquidity hoarding | Partial | None |
| **This work (CET)** | **Constitutive edge dissolution** | **Yes — continuous F_ij(t)** | **Explicit Ψ operator** |

CET subsumes Eisenberg-Noe as the special case β = 1. It adds a new contagion channel, a new early warning metric, and a new design principle for systemic resilience.

---

## Status

- [x] Formal mathematical specification
- [x] K4 cascade simulator
- [x] Phase transition analysis
- [x] Fragility index dashboard
- [x] 2008 empirical calibration (FRED data)
- [ ] SSRN preprint (in progress)
- [ ] Generalization to K_n networks
- [ ] Regulatory policy implications

---

## Author

**Yaksh** — BTech CS (AIML), Saraswati Group of Colleges, Punjab Technical University  
GitHub: [@yakshmaan](https://github.com/yakshmaan)  
Prior work: [ML Trading Strategy Failure on Nifty 50](https://ssrn.com) — SSRN

---

## License

MIT License. If you use this framework in research, please cite this repository.

---

*The intuition for this model came from observing conditional dependency structures in small social networks, where bilateral relationships exist not intrinsically but as a function of shared mediating relationships. The formalization emerged from asking: what happens to a financial system when the reason two institutions trust each other disappears — before either of them fails?*
