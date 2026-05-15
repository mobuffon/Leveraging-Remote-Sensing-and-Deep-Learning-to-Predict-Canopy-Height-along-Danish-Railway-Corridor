#!/usr/bin/env bash
# Run every section script in order. Outputs land under figures/ and tables/.
# Run from the repo root with the `canopy-height` conda env active.
set -euo pipefail

cd "$(dirname "$0")/../.."

echo "[1/10] Section 1 — canopy height …"
python app/thesis_data_exploration/scripts/section1_canopy_height.py

echo "[2/10] Section 2 — distance-to-track geometry …"
python app/thesis_data_exploration/scripts/section2_distance.py

echo "[3/10] Section 3 — wind climate …"
python app/thesis_data_exploration/scripts/section3_wind.py

echo "[4/10] Section 4 — soil …"
python app/thesis_data_exploration/scripts/section4_soil.py

echo "[5/10] Section 5 — drainage …"
python app/thesis_data_exploration/scripts/section5_drainage.py

echo "[6/10] Section 6 — tree allometry …"
python app/thesis_data_exploration/scripts/section6_allometry.py

echo "[7/10] Section 7 — Mikkelsen Table 4.1 reference …"
python app/thesis_data_exploration/scripts/section7_table41_reference.py

echo "[8/10] Section 8 — ML vs LiDAR height …"
python app/thesis_data_exploration/scripts/section8_ml_vs_gt.py

echo "[9/10] Section 9 — per-corridor input contrasts …"
python app/thesis_data_exploration/scripts/section9_corridor_contrasts.py

echo "[10/10] Section 10 — resolution …"
python app/thesis_data_exploration/scripts/section10_resolution.py

echo
echo "All sections complete. See app/thesis_data_exploration/README.md for the inventory."
