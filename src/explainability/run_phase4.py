"""Phase 4 orchestrator: SHAP extraction, global ranking, tipping points, subgroup audit.

    python -m src.explainability.run_phase4
"""

import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, TABLES_DIR
from src.explainability import visualizer as viz
from src.explainability.tree_shap import extract_oof_shap
from src.models.trainer import load_matrix


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    phi, base, names = extract_oof_shap()
    X, _ = load_matrix("relational")
    assert list(X.columns) == names
    X_num = viz.numeric_view(X)

    # Task 4.2
    imp = viz.global_importance(phi, names)
    imp.to_csv(TABLES_DIR / "shap_global_importance.csv", index=False)
    share = viz.relational_share(imp)
    share.to_csv(TABLES_DIR / "shap_group_share.csv")
    print("\nImportance share by group:\n", share.round(3).to_string())
    top10 = imp.head(10)
    print("\nTop 10 features:\n", top10[["rank", "feature", "group", "mean_abs_shap", "share_pct"]].round(4).to_string(index=False))
    rel_top = imp[imp.group.isin([viz.GROUPS[2], viz.GROUPS[3]])].head(10)
    print("\nTop 10 relational features:\n", rel_top[["rank", "feature", "mean_abs_shap", "share_pct"]].round(4).to_string(index=False))
    viz.beeswarm_top25(phi, X_num, imp)

    # Task 4.3
    extra = [f for f in rel_top.feature if f not in [p[0] for p in viz.DEPENDENCE_PANELS]][:5]
    tip = viz.dependence_figure_and_tipping(phi, X_num, names, extra)
    tip.to_csv(TABLES_DIR / "shap_tipping_points.csv", index=False)
    print("\nTipping points:\n", tip.round(4).to_string(index=False))

    # Task 4.4
    sub = viz.subgroup_disparities(phi, X, names, imp)
    sub.to_csv(TABLES_DIR / "subgroup_shap_disparities.csv", index=False)
    cols = ["rank", "feature", "group", "I_male", "I_female", "rel_diff_gender", "rel_spread_age", "spearman_with_age", "spearman_with_male"]
    print("\nGender-flagged:\n", sub[sub.flag_gender][cols].round(3).to_string(index=False))
    print("\nAge-flagged:\n", sub[sub.flag_age][cols].round(3).to_string(index=False))
    print("\nDirect protected attributes:\n", sub[sub.direct_protected_attribute][cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
