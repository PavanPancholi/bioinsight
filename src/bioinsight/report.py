"""Turn an analysis into one self-contained HTML file."""

from html import escape

import pandas as pd

from bioinsight import plots
from bioinsight.analysis import FDR, MIN_LOG2_FOLD, AnalysisResult

STYLE = """
body{font:16px/1.55 system-ui,sans-serif;color:#191919;
max-width:960px;margin:40px auto;padding:0 20px}
h1{margin-bottom:0}h2{margin-top:44px}.muted{color:#666}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid #e8e8e8}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
"""


def _table(frame: pd.DataFrame) -> str:
    numeric = [pd.api.types.is_numeric_dtype(kind) for kind in frame.dtypes]
    marks = [' class="n"' if flag else "" for flag in numeric]
    head = "".join(f"<th{m}>{escape(str(c))}</th>" for c, m in zip(frame, marks, strict=True))
    body = ""
    for row in frame.itertuples(index=False):
        cells = (f"{v:.3g}" if isinstance(v, float) else escape(str(v)) for v in row)
        body += "<tr>" + "".join(f"<td{m}>{c}</td>" for c, m in zip(cells, marks, strict=True))
        body += "</tr>"
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def render_report(result: AnalysisResult) -> str:
    # Plotly treats text as HTML, and names come from uploaded files, so escape them here.
    clean = {label: escape(str(label)) for label in result.labels.unique()}
    labels = result.labels.map(clean)
    group, reference = clean[result.group], clean[result.reference]
    differential = result.differential.rename(index=lambda gene: escape(str(gene)))
    summary, hits = result.summary(), result.significant_genes

    figures = [plots.pca_scatter(result.pca, labels),
               plots.volcano(differential, group, reference, FDR, MIN_LOG2_FOLD)]
    if len(hits) >= 2:
        expression = result.expression.rename(columns=lambda gene: escape(str(gene)))
        figures.append(plots.heatmap(expression, labels,
                                     [escape(str(gene)) for gene in hits.index[:40]]))
    # The first figure carries the Plotly library, so the file also works offline.
    charts = [figure.to_html(full_html=False, include_plotlyjs=index == 0)
              for index, figure in enumerate(figures)]

    outliers = ", ".join(map(escape, summary["outlier_samples"])) or "none"
    genes = hits.head(25).reset_index()[["gene", "log2_fold_change", "p_value", "fdr"]]
    parts = [
        f"<h1>{escape(result.name)}</h1>",
        f'<p class="muted">{group} compared with {reference}, {summary["samples"]} samples, '
        f'{summary["genes_tested"]:,} genes tested, normalisation: {result.normalisation}</p>',
        f"<p><strong>Genes that differ: {len(hits):,}</strong>, at a false discovery rate "
        f"below {FDR} and at least a {2 ** MIN_LOG2_FOLD:.0f}-fold change: "
        f"{summary['genes_higher']:,} higher and {summary['genes_lower']:,} lower in {group}.</p>",
        "".join(f"<p>Note: {escape(note)}</p>" for note in result.notes),
        "<h2>Sample overview</h2>", charts[0],
        f"<p>Possible outlier samples: {outliers}. Clustering without labels found "
        f"{summary['clusters']} clusters; agreement with the known groups is "
        f"{summary['cluster_agreement']:.2f} (adjusted Rand index, where 1 is a perfect "
        "match and 0 is chance).</p>",
        "<h2>Genes that differ</h2>", *charts[1:],
        _table(genes) if len(genes) else "<p>No gene passed both thresholds.</p>",
    ]
    if summary["models"]:
        parts += ["<h2>Predicting the group from expression</h2>",
                  "<p>Mean over 5-fold nested cross-validation.</p>",
                  _table(pd.DataFrame(summary["models"]))]
    parts.append('<p class="muted">For research and education only. '
                 "Not for clinical diagnosis.</p>")
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
            f"<title>{escape(result.name)} | BioInsight</title><style>{STYLE}</style></head>"
            f"<body>{''.join(parts)}</body></html>")
