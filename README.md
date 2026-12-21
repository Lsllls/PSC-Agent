# PSC-Agent: A Contract-Governed Neuro-Symbolic Dual-Loop Multi-Agent Framework for Trustworthy Computational Fluid Dynamics

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](pyproject.toml)
[![OpenFOAM 10](https://img.shields.io/badge/OpenFOAM-Foundation%2010-2E7D32.svg)](native/steadyBudgetAudit)

Official source code, native OpenFOAM 10 conservation auditor (`steadyBudgetAudit`), benchmark prompts, zero-leakage knowledge base, publication figures, and complete structured experimental datasets accompanying the manuscript:

> **PSC-Agent: A contract-governed neuro-symbolic dual-loop multi-agent framework for trustworthy computational fluid dynamics**  
> （中文题目：*PSC-Agent：面向可信计算流体力学的契约治理神经符号双闭环多智能体框架*）

<p align="center">
  <img src="figures/fig1_psc_agent_architecture.png" alt="PSC-Agent Neuro-Symbolic Architecture" width="96%"/>
</p>

---

## Overview

Existing large language model (LLM) workflows for computational fluid dynamics (CFD) automation lack formal well-posedness gates, allow unconstrained repair retries to silently alter initial/boundary conditions or fluid properties, and equate zero solver exit codes with physical credibility. **PSC-Agent** addresses these structural bottlenecks through three coupled mechanisms without relying on any case templates:

1. **Immutable Physical Simulation Contract & Orthogonal Permission Projection (Section 2.1, Algorithm 2)**  
   Every natural-language request is compiled into an immutable contract $\mathcal{C} = (\mathcal{P}, \mathcal{A}, \mathcal{O})$ with four-state epistemic provenance (`EXPLICIT`, `DERIVED`, `DEFAULT`, `UNRESOLVED`), verbatim character-span verification, 7D SI dimensional algebra, and independent dual-pass fail-closed auditing. Orthogonal permission projection uniquely partitions immutable specifications ($x_{\text{fix}}$) from authorized tunable discretization parameters ($x_{\text{adj}}$), sealed by a canonical SHA-256 digest ($d_C$).
2. **Rigid Neuro-Symbolic Authority Boundary (Section 2.2, Algorithm 1)**  
   Four stateless LLM agents (`store = false`, strict JSON Schema) are restricted to semantic planning, zero-leakage dictionary synthesis, declarative Patch DSL proposals, and read-only terminal review. A deterministic symbolic execution kernel holds exclusive authority over filesystem writes, Patch DSL permission gating, SHA-256 TOCTOU verification ($d_C' \equiv d_C$), isolated OpenFOAM 10 execution, and terminal verdict locking.
3. **Decoupled L1 / L2 Dual Closed Loops (Sections 2.3–2.4, Algorithms 3–4)**  
   - **Loop 1 (L1, Execution Reliability):** Three-stage deterministic pre-solve admission (AST/OF10 check → contract $x_{\text{fix}}$ guard → `blockMesh`/`setFields`/`checkMesh`) paired with bounded atomic transactions ($B_{\text{L1}} = 6, B_{\text{PDE}} = 12$) and byte-level rollback enforcing $\text{STR} = 0$.
   - **Loop 2 (L2, Physical Credibility):** Orthogonal Verification $\times$ Evidence adjudication, three-tier physical boundedness grading ($\varepsilon_{\text{fp}} = 10^{-4}, \varepsilon_{\text{hard}} = 10^{-2}$), independent finite-volume conservation auditing across all eight OpenFOAM 10 solver families (including our read-only C++ steady three-conservation utility `steadyBudgetAudit`), and lexicographic non-degrading tuning strictly inside $x_{\text{adj}}$ ($B_{\text{L2}} = 4, \gamma = 0.85$).

---

## Summary of Headline Results

| Benchmark | Track / Scope | Headline Quantitative Results | Primary Artifacts |
| :--- | :--- | :--- | :--- |
| **Exp 1** (Table 3, Fig. 2) | Controlled NL Compilation ($n=80$, C1–C4) | **100.00%** ill-posed recall, **0.00%** C3 missing-parameter hallucination (vs. B2 87.50% / 25.00%, one-sided McNemar $p=0.031$), **98.43%** four-state provenance accuracy | [`results/exp1_contract_benchmark/`](results/exp1_contract_benchmark/) |
| **Exp 2** (Tables 4–6, Figs. 3–5) | FoamBench-126 across 8 solvers (274 runs: A1=126, A2=126, A2-Mesh=22) | **0.00%** STR (0/274), **100.0%** SHA-256 digest invariance, **100.0%** terminal review consistency (258/258); **A1**: **99.21%** L1/L2, **95.24%** L3 (**100.0%** on all 16 Advanced cases); **A2**: **71.43%** strict PASS, **−54.8%** WARN, **−18.14%** tokens (Wilcoxon $p=0.0119$), **5/5** runtime unauthorized edits blocked & rolled back; **15.6%–15.8%** governance token share | [`results/exp2_foambench126/`](results/exp2_foambench126/) |
| **Exp 3** (Table 7, Figs. 6–10) | ASME V&V 20 / AIAA G-077 (5 canonical flows, 40 sweeps, 33 GCI metrics) | Oblique shock: $0.006^\circ$ angle / $0.014\%$ pressure-ratio error; Cavity ($\text{Re}=100,400,1000$): $u$-RMSE $0.00088$–$0.00221$, $p_{\text{obs}}=1.58$–$2.12$; Pitz–Daily: $1.74\%$ reattachment error; 3D VOF+AMR dam-break: $1.89\times 10^{-6}$ closed-volume drift; 3D squareBend: $4$–$5$ decade three-conservation closure, $0.59\%$ under-relaxation invariance | [`results/exp3_asme_vv20/`](results/exp3_asme_vv20/) |
| **Appendix A** (Tables A1–A2, Figs. A1–A27) | Full-spectrum in-situ `polyMesh` visualizations | 11 Basic representative PASS cases (all 8 solvers) + all 16 Advanced cases (100.0% coverage) | [`figures/appendix/`](figures/appendix/), [`figures/appendix_manifest.json`](figures/appendix_manifest.json) |

---

## Repository Structure

```text
PSC-Agent-GitHub/
├── configs/
│   ├── default.yaml                    # Default runtime config (gpt-6-sol / high, OpenAI Responses API)
│   └── models_presets.yaml             # Presets for OpenAI Responses, Gemini Native v1, and OpenAI-compatible gateways
├── native/steadyBudgetAudit/           # Read-only OpenFOAM 10 C++ steady mass/momentum/energy conservation auditor
│   ├── steadyBudgetAudit.C
│   └── Make/{files, options}
├── src/psc_agent/                         # Complete PSC-Agent Python implementation
│   ├── contracts/                      # Contract schema, 7D SI dimensions, compiler, dual-pass, orthogonal projection
│   ├── openfoam/                       # AST parser, Patch DSL gate, SHA-256 digests, field I/O, WSL/OpenFOAM runner
│   ├── loops/                          # L1 execution loop, L2 physical credibility loop, conservation auditors, FSM orchestrator
│   ├── rag/                            # Zero-leakage OpenFOAM 10 knowledge retriever
│   ├── llm/                            # Stateless JSON-schema LLM client & structured prompts
│   ├── baselines/                      # Unconstrained B2 baseline for Exp 1
│   ├── logging_io/                     # Structured JSONL event/audit/telemetry loggers
│   └── experiments/                    # Exp 1–3 runners, dataset builder, statistical analyzer
├── tests/                              # Unit & integration test suite (13 test modules, pytest)
├── scripts/
│   ├── build_steady_audit.sh           # Linux / WSL2 build script for steadyBudgetAudit
│   ├── build_steady_audit.ps1          # Windows PowerShell wrapper for WSL2 OpenFOAM 10 build
│   └── run_smoke.ps1                   # Quick verification script
├── data/
│   ├── cases_manifest.csv              # FoamBench-126 case manifest (110 Basic + 16 Advanced)
│   ├── prompts/                        # Natural-language prompt benchmarks (Exp 1 80 cases, Exp 2 A1/A2/A2-Mesh)
│   ├── rag_corpus/                     # Zero-leakage general OpenFOAM 10 knowledge corpus + leakage_audit.json
│   ├── external_assets/                # Read-only non-text mesh geometry & reactingFoam chemistry mechanism files
│   └── reference/                      # SHA-256 checksum manifests (reference.json) for all 126 independent OpenFOAM 10 references
├── results/                            # Complete structured empirical datasets (sanitized for public release)
│   ├── master_metrics.json             # Master metrics backing Paper Tables 1–7 and Figs. 2–10
│   ├── exp1_contract_benchmark/        # Exp 1: psc_agent/ (incl. 35 frozen contracts) & b2_unconstrained/
│   ├── exp2_foambench126/              # Exp 2: paired_a1_vs_a2/, track_a1_full_spec/ (126), track_a2_physics_only/ (126), track_a2_open_mesh/ (22)
│   └── exp3_asme_vv20/                 # Exp 3: analysis/ (33 Roache GCI metrics & sweep curves) + phase1_nl_base/ (4 NL cold-start cases)
└── figures/                            # All 37 publication figures + reproducible plotting scripts
    ├── generate_paper_figures.py       # Standalone script reproducing Figs. 2–10 directly from results/
    ├── generate_appendix_figures.py    # In-situ polyMesh tri-panel renderer (for full OpenFOAM field archives)
    ├── appendix_manifest.json          # Full prompts and quantitative metrics for Appendix A Tables A1–A2
    ├── fig1_psc_agent_architecture.png ... fig10_vv_squarebend_closure.png
    └── appendix/                       # fig_A1 ... fig_A27
```

---

## Paper-to-Artifact Traceability

| Manuscript Element | Code Implementation | Empirical Data / Output |
| :--- | :--- | :--- |
| **Algorithm 1** (End-to-end protocol) | [`src/psc_agent/loops/orchestrator.py`](src/psc_agent/loops/orchestrator.py) | [`figures/fig1_psc_agent_architecture.png`](figures/fig1_psc_agent_architecture.png) |
| **Algorithm 2** (Contract compilation & orthogonal projection) | [`src/psc_agent/contracts/compiler.py`](src/psc_agent/contracts/compiler.py), [`dimensions.py`](src/psc_agent/contracts/dimensions.py) | [`results/exp1_contract_benchmark/`](results/exp1_contract_benchmark/) |
| **Algorithm 3** (L1 execution loop & Patch DSL) | [`src/psc_agent/loops/l1_execution.py`](src/psc_agent/loops/l1_execution.py), [`src/psc_agent/openfoam/patch_dsl.py`](src/psc_agent/openfoam/patch_dsl.py) | `results/exp2_foambench126/*/logs/l1_events_transactions.jsonl` |
| **Algorithm 4** (L2 physical audit & tuning) | [`src/psc_agent/loops/l2_credibility.py`](src/psc_agent/loops/l2_credibility.py), [`conservation.py`](src/psc_agent/loops/conservation.py), [`native/steadyBudgetAudit/`](native/steadyBudgetAudit/) | `results/exp2_foambench126/*/logs/l2_audits_trajectories.jsonl` |
| **Table 3 & Fig. 2** (Exp 1 benchmark) | [`src/psc_agent/experiments/runner_exp2.py`](src/psc_agent/experiments/runner_exp2.py) | [`results/exp1_contract_benchmark/`](results/exp1_contract_benchmark/), [`figures/fig2_exp1_contract_benchmark.png`](figures/fig2_exp1_contract_benchmark.png) |
| **Tables 4–6 & Figs. 3–5** (Exp 2 FoamBench-126) | [`src/psc_agent/experiments/runner_exp1.py`](src/psc_agent/experiments/runner_exp1.py), [`analyzer.py`](src/psc_agent/experiments/analyzer.py) | [`results/exp2_foambench126/`](results/exp2_foambench126/), [`results/master_metrics.json`](results/master_metrics.json) |
| **Table 7 & Figs. 6–10** (Exp 3 ASME V&V 20) | [`src/psc_agent/experiments/runner_exp5_vv.py`](src/psc_agent/experiments/runner_exp5_vv.py) | [`results/exp3_asme_vv20/`](results/exp3_asme_vv20/), [`figures/fig6_vv_oblique_shock.png`](figures/fig6_vv_oblique_shock.png)–[`fig10_vv_squarebend_closure.png`](figures/fig10_vv_squarebend_closure.png) |
| **Appendix A** (Tables A1–A2, Figs. A1–A27) | [`figures/generate_appendix_figures.py`](figures/generate_appendix_figures.py) | [`figures/appendix_manifest.json`](figures/appendix_manifest.json), [`figures/appendix/`](figures/appendix/) |
| **Appendix B** (System Prompts B.1–B.6) | [`src/psc_agent/llm/prompts.py`](src/psc_agent/llm/prompts.py) | Complete verbatim system prompts for all 4 stateless LLM agents (6 stages) |

> **Note on Internal Module Naming:** Within `src/psc_agent/experiments/`, the Python runner filenames retain their original engineering IDs (`runner_exp2.py` runs **Paper Exp 1**; `runner_exp1.py` runs **Paper Exp 2**; `runner_exp5_vv.py` runs **Paper Exp 3**). All exported datasets under `results/` and all figure files under `figures/` follow the exact final manuscript numbering (**Exp 1–3**, **Figs. 1–10**, **Figs. A1–A27**).

---

## Data Scope & Telemetry Provenance Note

1. **Model & Telemetry Provenance:** The multi-agent backbone used for the reported experiments was **`gpt-6-sol` (`reasoning_effort = "high"`)**. Private API gateway endpoints (`<REDACTED_ENDPOINT>`) and local filesystem paths remain sanitized for privacy.
2. **GitHub File-Size Packaging:** Raw OpenFOAM transient volume-field snapshots and `polyMesh` directories across the 274 FoamBench runs and 40 V&V sweeps occupy **66.35 GB**, and the external FoamBench-126 reference field archive occupies **1.64 GB** (including 10 `damBreakWithObstacle` cases exceeding GitHub's 100 MB single-file hard limit). Accordingly, this repository includes **100% of the structured experimental evidence**—all JSON/JSONL audit logs (including `llm_calls.jsonl`, `planning_provenance.jsonl`, `l1_events_transactions.jsonl`, `l2_audits_trajectories.jsonl`, `field_fidelity.jsonl`, `rag_retrieval_audit.jsonl`, `run_summary.jsonl`, and `system_telemetry.jsonl`), all 35 frozen Exp 1 contracts, all statistical test summaries, all 33 Roache GCI verification records, and for every one of the **278 end-to-end runs** (`126 + 126 + 22 + 4`), its `contract.json`, `audit_report.json`, `summary.json`, `executive_summary.json`, and complete synthesized OpenFOAM 10 dictionaries (`system/`, `constant/`, `0/`). Any individual OpenFOAM field can be deterministically regenerated locally by running the corresponding solver on the archived `openfoam_dicts/` together with `data/external_assets/`.

---

## Quickstart & Reproduction

### 1. Environment Installation

```bash
python -m venv .venv
source .venv/bin/activate        # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[test]"         # Or: pip install -r requirements.txt
```

### 2. Verify Installation (Unit & Integration Tests)

All 13 test suites run offline without live API credentials:

```bash
pytest -q
```

### 3. Reproduce Manuscript Figures 2–10 (Offline, Zero API Calls)

Regenerate all quantitative publication figures directly from the archived JSON/CSV artifacts in `results/`:

```bash
python figures/generate_paper_figures.py
```

### 4. Compile Native OpenFOAM 10 Auditor (`steadyBudgetAudit`)

Requires [OpenFOAM Foundation 10](https://openfoam.org/version/10/) (Linux or Windows WSL2 Ubuntu 22.04):

```bash
# Linux / WSL2
bash scripts/build_steady_audit.sh

# Windows PowerShell (invokes WSL2 Ubuntu)
.\scripts\build_steady_audit.ps1
```

### 5. Run Live Experiments

Copy `.env.example` to `.env` (or export environment variables) with your own API credentials:

```bash
export OPENAI_API_KEY="your-api-key"
# Optional overrides: PSC_LLM_MODEL, PSC_LLM_BASE_URL, PSC_LLM_REASONING_EFFORT

# Exp 1: Upstream Contract Compilation Benchmark (n = 80)
python psc_agent_cli.py run-exp2 --config configs/default.yaml --mode psc_agent
python psc_agent_cli.py run-exp2 --config configs/default.yaml --mode b2_unconstrained

# Exp 2: Dual-Track FoamBench-126 Benchmark
python psc_agent_cli.py run-exp1 --config configs/default.yaml --track A1_full_spec
python psc_agent_cli.py run-exp1 --config configs/default.yaml --track A2_physics_only
python psc_agent_cli.py run-exp1 --config configs/default.yaml --track A2_open_mesh

# Exp 3: ASME V&V 20 Canonical Benchmarks
python -m psc_agent.experiments.runner_exp5_vv --config configs/default.yaml
```

## License

This project is released under the [MIT License](LICENSE).
