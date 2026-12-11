# Analyses for the submitted version

These read-only analyses accompany the submitted version of the paper, and the figure and table
numbers below refer to that version. They only read `release/` and never call a network or an LLM.
The camera-ready analyses are in `camera_ready/`, whose README maps each camera-ready table and
figure to its files.

Graph names in folder names: `pretest` is the point-in-time graph used for every main result,
`orig` or `leaky_reference` is the full-sample graph examined in the look-ahead audit, and the
plain `main` runs under `aaai_cleangraph30/` and `main_split` under `aaai_fullscale_clean/` use the
train-only graph.

## Where each figure and table comes from

All paths below are relative to `release/outputs/reported/` unless they start with `analysis/`.

| Paper item | Files |
|---|---|
| Fig. 1 event trace and example chain | `analysis/outputs/event_example.json`, `analysis/outputs/example_chain.json` |
| Fig. 1 LLM answers, 39 payloads | `aaai_pt_llmfamily/per_payload_responses.json`, `analysis/outputs/payloads.json` |
| Fig. 2a, three graph windows | `aaai_cleangraph30/aaai_cleangraph30_pretest/main/metrics.json`, `aaai_cleangraph30/orig_check/metrics.json`, `aaai_cleangraph30/main/metrics.json`, `aaai_fullscale_pretest/results.json`, `aaai_fullscale_clean/results.json` |
| Fig. 2b, edge-sign agreement | `analysis/outputs/regraph.json`, `analysis/outputs/regraph500.json` |
| Fig. 2c, walk-forward with each graph | `aaai_cleangraph30/walkforward_clean.json` |
| Fig. 3a, direction by period | `aaai_pt_core/regime_diag/regime_diag.json` |
| Fig. 3b, gates | `aaai_pt_gates/gate_ladder_pretest.json`, `aaai_pt_gates/robust_gates_pretest.json`, `aaai_pt_gatewf/gatewf.json` |
| Fig. 4, walk-forward and horizon | `aaai_cleangraph30/walkforward_clean.json`, `aaai_fullscale_clean/walkforward.json`, `aaai_pt_core/horizon/horizon.json` |
| Table 1 | `aaai_cleangraph30/aaai_cleangraph30_pretest/`, `aaai_fullscale_pretest/`, `aaai_pt_baselines/`, `aaai_selective_logistic_threshold_audit/` |
| Table 2 and Section 4.6 | `aaai_pt_core/` (timing, legs and costs, ablations), `aaai_pt_structure/`, `aaai_pt_llmfamily/`, `aaai_ppodetails/` |

`analysis/outputs/plotted_values.json` records every value drawn in Figures 2 to 4.

## Re-running the analyses

Python 3.11 with numpy; the figure script also needs matplotlib. Scripts that rebuild graphs or events
need the price files described in the top-level README, while `figures.py` needs only the result files.
From the repository root:

```bash
python analysis/scripts/regraph.py        release  out          # rebuild the 30-stock graphs, Fig. 2b
python analysis/scripts/regraph500.py     release  out          # rebuild the 500-stock graphs
python analysis/scripts/payloads.py       release  out/payloads.json
python analysis/scripts/detector_check.py release                # how many events pass |z| > 2.5
python analysis/scripts/event_example.py  release  out/event_example.json
python analysis/scripts/example_chain.py  release  out/example_chain.json
python analysis/scripts/figures.py release/outputs/reported analysis/outputs out
```

`analysis/scripts/fig_overview.tex` is the TikZ source of Figure 1; its numbers come from the
example-chain and payload files above.
