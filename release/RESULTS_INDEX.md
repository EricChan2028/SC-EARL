# Reported-results index

All paths below are relative to the anonymous package. Large derived stream
arrays are omitted; their generating scripts and source data are included.

| Paper evidence | Result artifact |
|---|---|
| Release end-to-end anchor | `outputs/reported/release_smoke_test/result.json` |
| 30-stock primary main split | `outputs/reported/aaai_cleangraph30/aaai_cleangraph30_pretest/main/metrics.json` |
| 30-stock strict/main graph builds | `outputs/reported/aaai_cleangraph30/graph_build.json` |
| 30-stock walk-forward | `outputs/reported/aaai_cleangraph30/walkforward_clean.json` |
| 30-stock significance | `outputs/reported/aaai_pt_core/significance/report.json` |
| Ablations | `outputs/reported/aaai_pt_core/ablations/ablations.json` |
| Horizon sensitivity | `outputs/reported/aaai_pt_core/horizon/horizon.json` |
| Execution and cost stress | `outputs/reported/aaai_pt_core/legs_costs/legs_costs.json` and `outputs/reported/aaai_pt_core/timing/timing_pretest.json` |
| PPO seed control | `outputs/reported/aaai_pt_core/ppo_seeds/ppo_seeds.json` |
| Regime diagnostics | `outputs/reported/aaai_pt_core/regime_diag/regime_diag.json` |
| Gate walk-forward | `outputs/reported/aaai_pt_gatewf/gatewf.json` |
| LLM-family sensitivity | `outputs/reported/aaai_pt_llmfamily/results.json` |
| 500-stock primary main split | `outputs/reported/aaai_fullscale_pretest/results.json` |
| 500-stock walk-forward | `outputs/reported/aaai_fullscale_clean/walkforward.json` |
| Deployable selective-logistic audit | `outputs/reported/aaai_selective_logistic_threshold_audit/results.json` |
| Point-in-time graph drift | `outputs/reported/aaai_fullscale_pretest/edge_drift_pretest.json` and `outputs/reported/aaai_fullscale_clean/edge_drift.json` |
| Data provenance | `outputs/reported/aaai_provenance/provenance_audit.json` |

The `test_topk_diagnostic` fields are retained for provenance and must not be
described as deployable thresholds. The deployable rows are
`validation_fixed`, `train_fixed`, and `train_tail_fixed`.
