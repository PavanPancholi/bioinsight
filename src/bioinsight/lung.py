"""The main experiment: tell two lung cancer subtypes apart, then test on another hospital."""

import json
import logging
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from bioinsight import tracking
from bioinsight.config import RANDOM_SEED
from bioinsight.data import recount
from bioinsight.evaluation import (
    METRICS,
    bootstrap_interval,
    choose_model,
    cross_validate,
    fit_final,
    score,
)
from bioinsight.models import gene_importance, model_specs

log = logging.getLogger(__name__)

POSITIVE = "LUSC"
# Proteins pathologists already stain for: p63/p40 and CK5 (squamous), TTF-1 and napsin A
# (adenocarcinoma). A model on thousands of genes should be compared with these four.
MARKERS = ["TP63", "KRT5", "NKX2-1", "NAPSA"]
OPTIONS = {"normalisation": "log_cpm", "n_genes": 2000, "min_mean": 1.0}


def run(data_dir: Path, model_dir: Path, results_dir: Path, database_url: str) -> dict:
    X, y = recount.load(data_dir, "tcga")
    X_test, y_test = recount.load(data_dir, "uppsala")

    # 1. Compare models using the training cohort only.
    results = [cross_validate(spec, X, y, POSITIVE, OPTIONS) for spec in model_specs(MARKERS)]
    # 2. Commit to one model before the external cohort is scored.
    chosen = choose_model(results)
    log.info("Chosen by cross-validation: %s", chosen.spec.title)

    # 3. Refit every model on all of TCGA and score it once on the Uppsala cohort.
    truth = (y_test == POSITIVE).to_numpy()
    scores, summary_models, external = [], [], {}
    for result in results:
        name = result.spec.name
        model = fit_final(result.spec, X, y, OPTIONS)
        probability = model.predict_proba(X_test)[:, list(model.classes_).index(POSITIVE)]
        external[name] = probability
        external_scores = score(truth, probability)
        low, high = bootstrap_interval(truth, probability)
        for metric in METRICS:
            scores.append({"model": name, "evaluation": "cross_validation", "metric": metric,
                           "value": float(result.folds[metric].mean()),
                           "spread": float(result.folds[metric].std())})
            scores.append({"model": name, "evaluation": "external", "metric": metric,
                           "value": float(external_scores[metric]), "spread": None})
        summary_models.append({
            "name": name,
            "title": result.spec.title,
            "is_baseline": result.spec.is_baseline,
            "cross_validation": {m: round(float(result.folds[m].mean()), 4) for m in METRICS},
            "cross_validation_sd": {m: round(float(result.folds[m].std()), 4) for m in METRICS},
            "external": {m: round(float(external_scores[m]), 4) for m in METRICS},
            "external_roc_auc_95ci": [round(low, 4), round(high, 4)],
        })
        if result is chosen:
            final_model = model

    # 4. Save the chosen model, its gene list and every number used in the README.
    importance = gene_importance(final_model)
    summary = {
        "task": "LUAD vs LUSC",
        "positive_class": POSITIVE,
        "chosen_model": chosen.spec.name,
        "chosen_model_title": chosen.spec.title,
        "selection_rule": "simplest model within one standard error of the best CV ROC-AUC",
        "training": {"cohort": "TCGA", "samples": len(y), **y.value_counts().to_dict()},
        "external": {"cohort": "Uppsala (SRP074349 / GSE81089)", "samples": len(y_test),
                     **y_test.value_counts().to_dict()},
        "settings": {**OPTIONS, "seed": RANDOM_SEED, "outer_folds": 5, "inner_folds": 3},
        "library_versions": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__},
        "models": summary_models,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    genes = importance.rename("coefficient").to_frame()
    genes["cv_stability"] = chosen.gene_stability.reindex(genes.index).fillna(0)
    genes[genes["coefficient"] != 0].to_csv(results_dir / "genes.csv", index_label="gene",
                                            float_format="%.5f")
    pd.DataFrame(external, index=y_test.index).assign(group=y_test).to_csv(
        results_dir / "external_predictions.csv", index_label="sample", float_format="%.5f")

    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, model_dir / "lung_subtype.joblib", compress=3)
    (model_dir / "lung_subtype.json").write_text(json.dumps({
        key: summary[key] for key in
        ("task", "positive_class", "chosen_model_title", "training", "external",
         "library_versions")
    } | {"external_metrics": next(m["external"] for m in summary_models
                                  if m["name"] == chosen.spec.name)}, indent=2) + "\n")

    with tracking.make_session_factory(database_url)() as session:
        experiment = tracking.record_experiment(
            session, "lung-subtype", tracking.fingerprint(X, y), summary["settings"], scores)
        log.info("Recorded as experiment %d", experiment.id)
    return summary
