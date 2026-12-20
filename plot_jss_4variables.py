#!/usr/bin/env python3
"""Herwig vs Pythia figure with four variables: one row each for the Les Houches angularity,
the soft-drop mass, C2 and tau32 (one observable of each kind), and one column
per sample point, so four sample points give a 4 x 4 figure.

Everything else is plot_jss_1d.py: the same inputs, options, plotting style and
output layout. The differences are the defaults: without --figure it draws
lha,msd,c2,tau32, and without --outputs it makes only that figure, as
figures/lha_msd_c2_tau32 in --outdir. See plot_jss_1d.py --help for the options.

Example:
  python3 plot_jss_4variables.py \\
      --herwig herwig/model_a.json herwig/model_b.json \\
      --pythia pythia/model_a.json pythia/model_b.json \\
      --ratio --outdir plots/
"""
import plot_jss_1d

FOUR_VARIABLES = ["lha", "msd", "c2", "tau32"]

if __name__ == "__main__":
    plot_jss_1d.main(default_figures=[FOUR_VARIABLES], default_outputs=["figures"])
