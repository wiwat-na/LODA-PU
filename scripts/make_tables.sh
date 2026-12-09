#!/bin/bash
# Rebuild every result table and figure from results/raw/ (no training needed).
# results/tables/tex/ holds the LaTeX tables exactly as included in the manuscript.
set -e; cd "$(dirname "$0")/.."
export RAW=results/raw TAB=results/tables
T=$TAB; mkdir -p $T/tex
# manuscript (revised version)
python fig_headroom.py $T/fig_headroom.pdf $T/fig_headroom_points.md     # Figure 2 (+ points table read by make_tex_tables.py)
python make_tex_tables.py                                               # Tables: PaySim, Elliptic, headroom, ablation, c sensitivity, practical
python fold_stats.py > /dev/null                                        # Table: rolling temporal windows
python revision_stats.py $T/revision_stats.md > /dev/null               # CIs and raw/Holm p values quoted in the text
# earlier summary tables (markdown)
python main_table.py $T/paysim_main_table.md
python ell_table.py $T/elliptic_table.md
python plugin_table.py $T/plugin_table.md
python auto_rule.py $T/auto_rule.md
python headroom.py $T/headroom.md $T/headroom.csv > /dev/null
python gonogo.py $T/paysim_delay_grid.md results/raw/paysim1.csv results/raw/paysim2_illicit.csv
python summarize.py results/raw/grid1.csv $T/amlworld_hi_grid1.md
echo "tables written to $T"
