#!/usr/bin/env bash
# run_pipeline.sh — Run the full VegRisk pipeline for Vendsysselbanen.
#
# Usage:
#   ./run_pipeline.sh                                # full pipeline, default 10 m + 5 m + 2.5 m grids
#   ./run_pipeline.sh "Vendsysselbanen"              # explicit line (currently the only supported line)
#   ./run_pipeline.sh --with-eval                    # also run the risk-evaluation pipeline at the end
#   ./run_pipeline.sh "Vendsysselbanen" --with-eval  # both
#
# Steps:
#   1. corridor.py       — extract CHM points within 100 m buffer (predictions_v2/data/gt_1km)
#   2. predict_height.py — join swin_multimodal predictions → height_predicted (10 m run)
#   3. wind_atlas.py     — Phase 0: GWA3 Weibull A/k sampling + power-law projection
#   4. soil_atlas.py     — Phase 3a: GEUS Jordartskort → mikkelsen_soil + drainage
#   5. stormfald.py      — Phases 1+2+3: uh_break, uh_over, return periods, stormfald_risk
#                          Cells with h < STORMFALD_MIN_HEIGHT_M (15 m) are gated out and
#                          tagged with potential_risk = (h ≥ d) instead.
#   6. grid.py           — aggregate to 10 m / 5 m / 2.5 m
#   7. risk_eval.py      — (only with --with-eval) GT-vs-predicted risk-scoring leaderboard

set -euo pipefail

export PYTHONUNBUFFERED=1
PYTHON="${PYTHON:-python}"
RUN="$PYTHON -u -m"

# Scope re-extended on 2026-05-09 to the full Frederikshavn-Aalborg-Hobro
# corridor backbone within the 16-tile northern-Jutland GT bbox.
LINES=(
    "Vendsysselbanen"
    "Østjyske Længdebane"
)

WITH_EVAL=0
POSITIONAL=()
for arg in "$@"; do
    case "$arg" in
        --with-eval) WITH_EVAL=1 ;;
        *) POSITIONAL+=("$arg") ;;
    esac
done
if [ ${#POSITIONAL[@]} -ge 1 ]; then
    LINES=("${POSITIONAL[0]}")
fi

for LINE in "${LINES[@]}"; do
    echo ""
    echo "════════════════════════════════════════════════════════════"
    echo "  Pipeline: $LINE"
    echo "════════════════════════════════════════════════════════════"

    echo ""
    echo "▶ [1/6] Corridor extraction"
    $RUN src.corridor.corridor --line-name "$LINE"

    echo ""
    echo "▶ [2/6] Join model-predicted heights"
    $RUN src.corridor.predict_height --line-name "$LINE" --resolution 10m

    echo ""
    echo "▶ [3/6] Wind atlas (GWA3 Weibull A, k → A_h)"
    $RUN src.corridor.wind_atlas --line-name "$LINE" --skip-download

    echo ""
    echo "▶ [4/6] Soil atlas (GEUS Jordartskort → mikkelsen_soil)"
    $RUN src.corridor.soil_atlas --line-name "$LINE"

    echo ""
    echo "▶ [5/6] Stormfald risk (Phases 1 + 2 + 3, 15 m gate)"
    $RUN src.corridor.stormfald --line-name "$LINE"

    echo ""
    echo "▶ [6/6] Grid aggregation (10 m, 5 m, 2.5 m)"
    $RUN src.corridor.grid --line-name "$LINE" --resolutions 10 5 2.5

    if [ "$WITH_EVAL" -eq 1 ]; then
        echo ""
        echo "▶ [7/7] Risk-scoring evaluation (GT vs predicted Stormfald)"
        $RUN src.corridor.risk_eval --line-name "$LINE"
    fi

    echo ""
    echo "✓ Done: $LINE"
done

echo ""
echo "All lines complete. Launch the dashboard:"
echo "  python -m marimo run app.marimo.py"
