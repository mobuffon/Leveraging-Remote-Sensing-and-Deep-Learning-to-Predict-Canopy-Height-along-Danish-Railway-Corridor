# Combined Risk-Eval v2

Output of `python -m src.corridor.risk_eval_combined_v2`.  Runs the metrics from `app/risk_eval/MVB_Eval_Adjustments.md` over the **union of all configured lines' corridor cells**.

Active lines: Vendsysselbanen, Østjyske Længdebane

**What this evaluation adds on top of `_combined/`:**
- 5-class κ (Branch1 + 4 risk classes), all corridor cells
- 5-class macro-F1 + per-class F1 (low/medium/high/very_high), all cells
- Branch-flip precision (B2 precision)
- Row-normalised 5×5 confusion matrices + heatmap PNGs

**Existing tier metrics also re-computed and shipped in each per-model CSV** so downstream thesis tables don't need to cross-reference `_combined/`:
- κ_B2 quadratic + jackknife SE/CI (Tier B / G4)
- macro-F1 B2 (Tier B)
- ROC-AUC binary at-risk T ≤ 18 yr (Tier G)
- R² + Pearson r on continuous risk score (Tier C)
- Top-100 hotspot recall (Tier F)
- Binary at-risk F1 / precision / recall (Tier A)

Regenerate with:

```bash
python -m src.corridor.risk_eval_combined_v2
```

Implementation: `src/corridor/risk_eval_combined_v2.py`.
