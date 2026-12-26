"""Streamlit dashboard. Run with: streamlit run dashboard/app.py"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from bioinsight import plots
from bioinsight.analysis import analyse
from bioinsight.config import MODEL_DIR
from bioinsight.data.io import DataError, read_expression, read_labels
from bioinsight.predict import Predictor
from bioinsight.report import render_report

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = {
    "Lung cancer subtypes (40 tumours, RNA-seq)": "lung",
    "Brown fat, normal vs high-fat diet (33 mice, microarray)": "mouse_diet",
}

st.set_page_config(page_title="BioInsight", layout="wide")


@st.cache_data(show_spinner="Analysing. Model comparison can take a minute.", max_entries=8)
def run_analysis(expression_file, expression_name, label_file, label_name, group, reference):
    return analyse(read_expression(expression_file, expression_name),
                   read_labels(label_file, label_name), group, reference, name=expression_name)


@st.cache_resource
def load_predictor() -> Predictor:
    return Predictor.load(MODEL_DIR)


def analysis_page() -> None:
    st.header("Analyse a dataset")
    source = st.radio("Data", ["Example", "Upload"], horizontal=True)
    if source == "Example":
        stem = EXAMPLES[st.selectbox("Example dataset", list(EXAMPLES))]
        expression, labels = (ROOT / "examples" / f"{stem}_{kind}"
                              for kind in ("expression.csv.gz", "labels.csv"))
    else:
        left, right = st.columns(2)
        types = ["csv", "tsv", "txt", "gz"]
        expression = left.file_uploader("Expression matrix: genes in rows, samples in columns",
                                        type=types)
        labels = right.file_uploader("Labels: sample, group", type=types)
        if not expression or not labels:
            st.info("Add both files to start.")
            return

    groups = sorted(read_labels(labels, labels.name).unique())
    if len(groups) < 2:
        raise DataError("The label file needs at least two different groups.")
    if source == "Upload":
        labels.seek(0)
    left, right = st.columns(2)
    group = left.selectbox("Compare", groups, index=len(groups) - 1)
    reference = right.selectbox("Against", [g for g in groups if g != group])
    result = run_analysis(expression, expression.name, labels, labels.name, group, reference)
    summary = result.summary()

    columns = st.columns(4)
    columns[0].metric("Samples", summary["samples"])
    columns[1].metric("Genes tested", f"{summary['genes_tested']:,}")
    columns[2].metric(f"Higher in {group}", f"{summary['genes_higher']:,}")
    columns[3].metric(f"Lower in {group}", f"{summary['genes_lower']:,}")
    st.caption("Genes count as different at a false discovery rate below 5% and at least a "
               "2-fold change.")
    for note in result.notes:
        st.info(note)

    overview, genes, models = st.tabs(["Samples", "Genes", "Models"])
    with overview:
        axes = list(result.pca.scores.columns[:6])
        left, right, _ = st.columns([1, 1, 4])
        x = left.selectbox("Horizontal axis", axes, index=0)
        y = right.selectbox("Vertical axis", axes, index=1)
        st.plotly_chart(plots.pca_scatter(result.pca, result.labels, x, y))
        st.markdown(f"Clustering without labels found **{summary['clusters']} clusters**. Their "
                    f"agreement with the known groups is **{summary['cluster_agreement']:.2f}** "
                    "(adjusted Rand index: 1 is a perfect match, 0 is chance).")
        st.dataframe(result.quality.assign(group=result.labels,
                                           cluster=result.clusters.assignments))
    with genes:
        st.plotly_chart(plots.volcano(result.differential, group, reference))
        hits = result.significant_genes
        if len(hits) >= 2:
            count = st.slider("Genes in heatmap", 2, min(100, len(hits)), min(40, len(hits)))
            st.plotly_chart(plots.heatmap(result.expression, result.labels,
                                          list(hits.index[:count])))
        st.dataframe(result.differential)
        st.download_button("Download gene table", result.differential.to_csv(), "genes.csv")
    with models:
        if summary["models"]:
            st.dataframe(pd.DataFrame(summary["models"]), hide_index=True)
            st.caption("Mean over 5-fold nested cross-validation.")
        else:
            st.write("No models were trained for this dataset.")
    st.download_button("Download full report", render_report(result), "report.html", "text/html")


def results_page() -> None:
    st.header("Lung cancer subtype model")
    metrics = json.loads((ROOT / "results" / "metrics.json").read_text())
    training, external = metrics["training"], metrics["external"]
    st.markdown(f"Models were trained on **{training['samples']:,} tumours from TCGA** and then "
                f"tested on **{external['samples']} tumours from Uppsala University Hospital**, "
                "which played no part in training or in choosing the model.")
    st.plotly_chart(plots.model_comparison(plots.comparison_rows(metrics),
                                           "Can the subtype be read from gene expression?"))
    st.caption("Bars show one standard deviation across folds for cross-validation, and a 95% "
               "bootstrap interval for the Uppsala cohort.")
    table = pd.DataFrame([{"model": m["title"], **m["external"]} for m in metrics["models"]])
    st.subheader("All scores on the Uppsala cohort")
    st.dataframe(table, hide_index=True)
    st.subheader(f"Genes used by the chosen model ({metrics['chosen_model_title']})")
    st.dataframe(pd.read_csv(ROOT / "results" / "genes.csv"), hide_index=True)
    st.caption("A positive coefficient points to LUSC, a negative one to LUAD. cv_stability is "
               "the share of folds in which the gene was among the 50 strongest.")


def prediction_page() -> None:
    st.header("Predict lung cancer subtype")
    st.write("Upload raw RNA-seq counts with GENCODE gene symbols in rows and samples in columns.")
    upload = st.file_uploader("Count matrix", type=["csv", "tsv", "txt", "gz"])
    use_example = st.checkbox("Use the example file", value=upload is None)
    path = ROOT / "examples" / "lung_expression.csv.gz" if use_example else upload
    if path is None:
        return
    predictions = load_predictor().predict(read_expression(path, path.name))
    st.dataframe(predictions, hide_index=True)
    st.download_button("Download predictions", predictions.to_csv(index=False), "predictions.csv")


PAGES = {"Analyse a dataset": analysis_page, "Model results": results_page,
         "Predict": prediction_page}

st.sidebar.title("BioInsight")
page = st.sidebar.radio("Page", list(PAGES), label_visibility="collapsed")
st.sidebar.caption("For research and education only. Not for clinical diagnosis.")
try:
    PAGES[page]()
except (DataError, FileNotFoundError) as error:
    st.error(str(error))
