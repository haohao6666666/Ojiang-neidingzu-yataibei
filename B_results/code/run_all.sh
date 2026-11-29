#!/bin/bash
# Run Task 1 spectral reconstruction, Task 2 stage analysis, and delay sensitivity checks.
# Requirements: python3 (numpy, scipy, pandas, scikit-learn, xgboost, lightgbm, matplotlib, python-calamine).
set -e
cd "$(dirname "$0")"
python3 q0_prepare.py      # extract and cache raw attachments (using corrected Attachment 1)
python3 q1_spectra.py      # Task 1: RLR outlier detection and continuous spectral surfaces
python3 q2a_process.py     # Task 2: signal reconstruction, four stages, carbon-oxygen balance
python3 q2b_delay.py       # Task 2: windowed cross-correlation and event delay checks
python3 fig_q2_o2_beat.py  # Oxygen-counter beat diagnostic figure
# Optional sensitivity check for +/-10% duct-volume perturbation:
#   python3 sens_delay_misestimation.py ../delay_and_soft_sensor ./sens_out
