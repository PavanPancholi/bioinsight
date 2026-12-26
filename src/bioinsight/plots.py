"""Plotly figures shared by the dashboard and the HTML report."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from bioinsight.differential import significant
from bioinsight.explore import PCAResult, cluster_order

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
RED, GREY = "#ec4647", "#b8b8b8"
INK, MUTED, GRID = "#191919", "#666666", "#e8e8e8"
DIVERGING = [[0, "#1757ac"], [0.25, "#84b9f3"], [0.5, "#efefef"], [0.75, "#f19a9a"], [1, "#b82c2d"]]


def _style(figure: go.Figure, title: str, x: str, y: str, height: int = 460) -> go.Figure:
    figure.update_layout(
        title={"text": title, "font": {"size": 16, "color": INK}, "x": 0, "xanchor": "left"},
        height=height, plot_bgcolor="white", paper_bgcolor="white",
        font={"family": "system-ui, sans-serif", "size": 13, "color": MUTED},
        margin={"l": 60, "r": 20, "t": 80, "b": 50},
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
    )
    figure.update_xaxes(title=x, gridcolor=GRID, zeroline=False)
    figure.update_yaxes(title=y, gridcolor=GRID, zeroline=False)
    return figure


def pca_scatter(pca: PCAResult, labels: pd.Series, x: str = "PC1", y: str = "PC2") -> go.Figure:
    figure = go.Figure()
    styles = zip(sorted(labels.unique()), (BLUE, ORANGE, AQUA), ("circle", "diamond", "square"),
                 strict=False)
    for group, color, symbol in styles:
        scores = pca.scores.loc[labels.index[labels == group]]
        figure.add_scatter(
            x=scores[x], y=scores[y], mode="markers", name=str(group), text=scores.index,
            marker={"color": color, "symbol": symbol, "size": 9,
                    "line": {"color": "white", "width": 1}},
            hovertemplate="%{text}<br>" + f"{x} %{{x:.1f}}, {y} %{{y:.1f}}<extra>{group}</extra>",
        )

    def axis(name: str) -> str:
        return f"{name} ({pca.explained[int(name[2:]) - 1]:.1%} of variance)"

    return _style(figure, "Samples by principal component", axis(x), axis(y))


def volcano(table: pd.DataFrame, group: str, reference: str, fdr: float = 0.05,
            min_fold: float = 1.0) -> go.Figure:
    hits = significant(table, fdr, min_fold)
    up = hits & (table["log2_fold_change"] > 0)
    # p-values can underflow to zero, which has no logarithm.
    height = -np.log10(table["fdr"].clip(lower=1e-300))
    figure = go.Figure()
    for mask, name, color in (
        (~hits, "Not significant", GREY),
        (up, f"Higher in {group} ({up.sum():,})", RED),
        (hits & ~up, f"Lower in {group} ({(hits & ~up).sum():,})", BLUE),
    ):
        figure.add_scattergl(
            x=table.loc[mask, "log2_fold_change"], y=height[mask], mode="markers", name=name,
            text=table.index[mask], marker={"color": color, "size": 6, "opacity": 0.7},
            hovertemplate="%{text}<br>log2 fold change %{x:.2f}<br>"
                          "-log10 FDR %{y:.1f}<extra></extra>",
        )
    for gene in table[hits].index[:8]:
        figure.add_annotation(x=table.loc[gene, "log2_fold_change"], y=height[gene], text=gene,
                              showarrow=False, yshift=11, font={"size": 11, "color": INK})
    figure.add_hline(y=-np.log10(fdr), line={"color": MUTED, "width": 1, "dash": "dot"})
    for fold in (-min_fold, min_fold):
        figure.add_vline(x=fold, line={"color": MUTED, "width": 1, "dash": "dot"})
    return _style(figure, "Differential expression",
                  f"log2 fold change ({group} vs {reference})", "-log10 FDR")


def heatmap(expression: pd.DataFrame, labels: pd.Series, genes: list[str]) -> go.Figure:
    values = expression[genes]
    z = (values - values.mean()) / values.std()
    # Cluster within each group so the group boundary stays visible.
    rows = []
    for group in sorted(labels.unique()):
        members = z.loc[labels.index[labels == group]]
        rows += cluster_order(members)[0] if len(members) > 2 else list(members.index)
    columns = cluster_order(z)[1] if len(genes) > 2 else genes
    z = z.loc[rows, columns].T
    figure = go.Figure(go.Heatmap(
        z=z.to_numpy(), x=list(range(z.shape[1])), y=z.index, zmid=0, zmin=-2.5, zmax=2.5,
        colorscale=DIVERGING, colorbar={"title": "z-score", "thickness": 12},
        customdata=np.tile([f"{s} ({labels[s]})" for s in z.columns], (z.shape[0], 1)),
        hovertemplate="%{y}<br>%{customdata}<br>z-score %{z:.2f}<extra></extra>",
    ))
    _style(figure, f"Top {len(genes)} differentially expressed genes", "", "",
           height=max(420, 17 * len(genes) + 140))
    start = 0
    for group in sorted(labels.unique()):
        size = int((labels == group).sum())
        figure.add_annotation(x=start + size / 2 - 0.5, y=1.0, yref="paper", yanchor="bottom",
                              text=f"{group} (n={size})", showarrow=False, font={"color": INK})
        if start:
            figure.add_vline(x=start - 0.5, line={"color": "white", "width": 4})
        start += size
    figure.update_xaxes(showticklabels=False, showgrid=False)
    figure.update_yaxes(showgrid=False, tickfont={"size": 11}, dtick=1)
    return figure


def model_comparison(rows: pd.DataFrame, title: str) -> go.Figure:
    """Dot plot. `rows` has columns model, evaluation, value, low, high (best model last)."""
    figure = go.Figure()
    series = zip(rows["evaluation"].unique(), (BLUE, ORANGE), (0.14, -0.14), strict=False)
    models = list(rows["model"].unique())
    for evaluation, color, offset in series:
        part = rows[rows["evaluation"] == evaluation]
        figure.add_scatter(
            x=part["value"], y=[models.index(m) + offset for m in part["model"]], mode="markers",
            name=evaluation, text=part["model"], marker={"color": color, "size": 10},
            error_x={"type": "data", "symmetric": False, "array": part["high"] - part["value"],
                     "arrayminus": part["value"] - part["low"], "color": color, "thickness": 2,
                     "width": 0},
            hovertemplate="%{text}<br>ROC-AUC %{x:.3f}<extra>" + evaluation + "</extra>",
        )
    _style(figure, title, "ROC-AUC", "", height=120 + 52 * len(models))
    figure.update_yaxes(tickvals=list(range(len(models))), ticktext=models, showgrid=False)
    figure.update_layout(margin={"l": 200})
    return figure


def comparison_rows(metrics: dict) -> pd.DataFrame:
    """Reshape results/metrics.json for `model_comparison`. The majority baseline is left out
    because its fixed 0.5 would squeeze every other model into a corner of the axis."""
    models = [m for m in metrics["models"] if m["name"] != "majority"]
    models.sort(key=lambda m: m["cross_validation"]["roc_auc"])
    rows = []
    for model in models:
        mean = model["cross_validation"]["roc_auc"]
        spread = model["cross_validation_sd"]["roc_auc"]
        low, high = model["external_roc_auc_95ci"]
        rows.append((model["title"], "TCGA cross-validation", mean, mean - spread, mean + spread))
        rows.append((model["title"], "Uppsala (independent)", model["external"]["roc_auc"],
                     low, high))
    return pd.DataFrame(rows, columns=["model", "evaluation", "value", "low", "high"])
