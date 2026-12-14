# Paper

IEEE conference format (`IEEEtran`). Figures are read from `../reports/figures/`.

```bash
cd paper
pdflatex main && pdflatex main     # bibliography is inline, no BibTeX run needed
```

Or upload `main.tex` plus the PNGs used (`pr_roc_curves_ablation`, `shap_beeswarm_top25`, `shap_dependence_ratios`, `cluster_default_rates`, `fairness_disparity_comparison`, `pareto_fairness_utility_curve`) to Overleaf and set `\graphicspath` accordingly.
