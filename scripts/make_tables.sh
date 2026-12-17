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
# manuscript, review round 2 (common random numbers, 20-seed primary contrasts): these overwrite the
# PaySim, Elliptic, ablation, c-sensitivity, practical and headroom tables above and add primary, weights, aml, stability
python make_tex_tables_r2.py $RAW $T/tex
rm -f $T/tex/ablation_diag.md $T/tex/elliptic_tests.md $T/tex/NOTES.md
python p0_stats.py $RAW test_all_auprc > $T/p0_paysim_contrasts.md
# review round 3: seed-level inference is in make_tex_tables_r2.py; R06 recency controls / AFT ablation and R04 traces
python make_tex_tables_r3.py $RAW $T/tex > /dev/null
echo "tables written to $T"
