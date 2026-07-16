#!/usr/bin/env python3

import numpy as np
import pandas as pd
import pathlib as pl
import seaborn as sns

import matplotlib.pyplot as plt

from scipy.stats import ttest_ind

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from statsmodels.stats.multitest import multipletests

RANDOM_SEED = 42
P_VALUE_THRESHOLD = 0.05
LOG2FC_THRESHOLD = 0.585
IMPUTE_NORMAL_WIDTH = 0.3
IMPUTE_NORMAL_DOWN_SHIFT = 1.8

SCRIPT_DIR = pl.Path(__file__).parent

CELL_LINES = ["denw6", "hayt1", "podx2", "puhk2", "romx1", "tuju1", "wibj2"]
HIGH_RESPONDERS = ["hayt1", "podx2", "tuju1"]
LOW_RESPONDERS = ["denw6", "puhk2", "romx1", "wibj2"]

DIANN_VERSIONS = ["DIANN1.8", "DIANN2.5"]

DRUG_PALETTE = {"DMSO": "#4ECDC4", "Atorvastatin": "#FF6B6B"}
RESPONSE_PALETTE = {"high": "#FF6B6B", "low": "#4ECDC4"}


def _load_data(data_dir):
    areas = pd.read_csv(data_dir / "pg_matrix.tsv", sep="\t", index_col=0)
    metadata = pd.read_csv(data_dir / "metadata.csv", index_col=0)

    # Split annotation columns from sample intensity columns
    sample_start = None
    for i, col in enumerate(areas.columns):
        s = str(col)
        if s.startswith("F:\\alba\\") or s.startswith("F:/alba/"):
            sample_start = i
            break

    if sample_start is None:
        raise ValueError("Could not find sample columns in pg_matrix.tsv")

    annotation = areas.iloc[:, :sample_start]
    areas = areas.iloc[:, sample_start:]

    # Clean column names to match metadata index (strip path + .raw)
    areas.columns = areas.columns.str.replace(r"^.*\\", "", regex=True).str.replace(
        r"\.raw$", "", regex=True
    )

    # Samples as rows, proteins as columns
    areas = areas.T

    # Intersect with metadata
    common = areas.index.intersection(metadata.index)
    areas = areas.loc[common]
    metadata = metadata.loc[common]

    return areas, metadata, annotation


def _normalize_data(areas, annotation):
    # Log2 transform
    areas = np.log2(areas.replace(0, np.nan))

    # Drop proteins with >30% missing values
    areas = areas.dropna(thresh=int(areas.shape[0] * 0.7), axis=1)

    # Keep proteins with >=2 unique peptide sequences
    if "N.Sequences" in annotation.columns:
        keep = annotation.index[annotation["N.Sequences"] >= 2]
        areas = areas.loc[:, areas.columns.isin(keep)]

    # Impute missing values (normal distribution)
    areas = areas.copy()
    for col in areas.columns:
        data = areas[col]
        observed = data.dropna()

        if len(observed) == 0 or len(observed) == len(data):
            continue

        mu, sigma = observed.mean(), observed.std(ddof=1)
        if sigma == 0:
            sigma = 0.01

        mu_impute = mu - IMPUTE_NORMAL_DOWN_SHIFT * sigma
        sigma_impute = IMPUTE_NORMAL_WIDTH * sigma
        n_missing = data.isna().sum()

        areas.loc[data.isna(), col] = np.random.normal(
            mu_impute, sigma_impute, n_missing
        )

    areas_imp = areas.copy()  # keep imputed values for CV calculation

    # Median-normalize by sample (row)
    areas_norm = areas.sub(areas.median(axis=1), axis=0)

    return areas_norm, areas_imp


def _compute_de_all(areas, metadata):
    groups = metadata["drug_treatment"]
    g1, g2 = np.sort(groups.unique())  # Atorvastatin, DMSO (alphabetical)

    expr_drug = areas.loc[groups == g1].T.astype(float)
    expr_dmso = areas.loc[groups == g2].T.astype(float)

    pvals, logfcs = [], []
    for prot in expr_drug.index:
        x, y = expr_drug.loc[prot], expr_dmso.loc[prot]
        pvals.append(ttest_ind(x, y, equal_var=False, nan_policy="omit")[1])
        logfcs.append(np.mean(x) - np.mean(y))

    pvals = np.array(pvals, dtype=float)
    pvals_adj = multipletests(pvals, method="fdr_bh")[1]

    return pd.DataFrame(
        {
            "UniProt": expr_drug.index,
            "p_value": pvals,
            "p_adj": pvals_adj,
            "log2FC": logfcs,
        }
    )


def _compute_de_per_cell_line(areas, metadata, cell_line):
    mask = metadata["cell_line"] == cell_line
    areas_cl = areas.loc[mask].T
    groups = metadata.loc[mask, "drug_treatment"]
    g1, g2 = np.sort(groups.unique())

    expr_drug = areas_cl.loc[:, groups == g1].astype(float)
    expr_dmso = areas_cl.loc[:, groups == g2].astype(float)

    pvals, logfcs = [], []
    for prot in expr_drug.index:
        x, y = expr_drug.loc[prot], expr_dmso.loc[prot]
        pvals.append(ttest_ind(x, y, equal_var=False, nan_policy="omit")[1])
        logfcs.append(np.mean(x) - np.mean(y))

    pvals = np.array(pvals, dtype=float)
    pvals_adj = multipletests(pvals, method="fdr_bh")[1]

    return pd.DataFrame(
        {
            "UniProt": expr_drug.index,
            "p_value": pvals,
            "p_adj": pvals_adj,
            "log2FC": logfcs,
        }
    )


def _compute_de_high_vs_low(areas_norm, metadata):
    relatives = []
    for _, meta_cl in metadata.groupby("cell_line"):
        dmso_idx = meta_cl[meta_cl["drug_treatment"] == "DMSO"].index
        treat_idx = meta_cl[meta_cl["drug_treatment"] == "Atorvastatin"].index

        dmso_mean = areas_norm.loc[dmso_idx].mean()
        relatives.append(areas_norm.loc[treat_idx] - dmso_mean)

    relatives = pd.concat(relatives).copy()  # .copy() to defragment
    relatives["response_group"] = metadata.loc[relatives.index, "response_group"]

    high = relatives[relatives["response_group"] == "high"]
    low = relatives[relatives["response_group"] == "low"]

    proteins = relatives.columns.difference(["response_group"])

    pvals, logfcs = [], []
    for prot in proteins:
        logfcs.append(high[prot].mean() - low[prot].mean())
        _, p = ttest_ind(high[prot], low[prot], equal_var=False, nan_policy="omit")
        pvals.append(p)

    pvals = np.array(pvals, dtype=float)
    pvals_adj = multipletests(pvals, method="fdr_bh")[1]

    return pd.DataFrame(
        {
            "UniProt": proteins,
            "p_value": pvals,
            "p_adj": pvals_adj,
            "log2FC": logfcs,
        }
    )


def _plot_pca(areas, metadata, output_path, hue="cell_line", style="drug_treatment"):
    metadata = metadata.copy()
    if "group" not in metadata.columns:
        metadata["group"] = metadata["cell_line"] + "_" + metadata["drug_treatment"]

    X = StandardScaler().fit_transform(areas)
    pca = PCA(n_components=2)
    comps = pca.fit_transform(X)

    df = pd.DataFrame(comps, columns=["PC1", "PC2"], index=areas.index)
    for col in [hue, style, "group"]:
        if col in metadata.columns:
            df[col] = metadata.loc[df.index, col]

    n_hue = df[hue].nunique() if hue in df.columns else 1
    palette = sns.color_palette("tab10", n_colors=n_hue)

    _, ax = plt.subplots(figsize=(12, 9))
    sns.scatterplot(
        data=df,
        x="PC1",
        y="PC2",
        hue=hue if hue in df.columns else None,
        style=style if style in df.columns else None,
        palette=palette,
        s=280,
        edgecolor="k",
        alpha=0.9,
        ax=ax,
    )
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)", fontsize=35, labelpad=5)
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)", fontsize=35, labelpad=5)

    ax.tick_params(axis="both", which="major", labelsize=20, length=6, width=1.5)
    
    ax.legend(
        fontsize=24, bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True, edgecolor="black"
    )
    plt.tight_layout(rect=[0, 0, 0.85, 1])

    

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close()


def _plot_volcano(stats, output_path, title="Volcano"):
    log_p = -np.log10(stats["p_value"].values)

    sig_up = (stats["p_value"] < P_VALUE_THRESHOLD) & (
        stats["log2FC"] > LOG2FC_THRESHOLD
    )
    sig_down = (stats["p_value"] < P_VALUE_THRESHOLD) & (
        stats["log2FC"] < -LOG2FC_THRESHOLD
    )
    ns = ~(sig_up | sig_down)

    _, ax = plt.subplots(figsize=(8, 10))
    ax.scatter(
        stats["log2FC"][ns], log_p[ns], color="#3b528b", alpha=0.3, s=80, label="NS"
    )
    ax.scatter(
        stats["log2FC"][sig_up],
        log_p[sig_up],
        color="#FF5E00",
        alpha=0.85,
        s=250,
        edgecolor="k",
        linewidth=0.4,
        label=f"Up ({sig_up.sum()})",
    )
    ax.scatter(
        stats["log2FC"][sig_down],
        log_p[sig_down],
        color="#00A6FF",
        alpha=0.85,
        s=250,
        edgecolor="k",
        linewidth=0.4,
        label=f"Down ({sig_down.sum()})",
    )

    ax.axhline(
        -np.log10(P_VALUE_THRESHOLD), color="gray", linestyle="--", linewidth=0.8
    )
    ax.axvline(LOG2FC_THRESHOLD, color="gray", linestyle="--", linewidth=0.8)
    ax.axvline(-LOG2FC_THRESHOLD, color="gray", linestyle="--", linewidth=0.8)

    ax.set_xlabel("log2FC", fontsize=35)
    ax.set_ylabel("-log10(p-value)", fontsize=35)
    ax.set_title(title, fontsize=30, pad=12)

    ax.legend(fontsize=20)
    plt.tick_params(axis="both", which="major", labelsize=25)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close()


def _plot_heatmap(data, col_colors, output_path, title=None, figsize=None):
    n_proteins = data.shape[0]
    if n_proteins == 0:
        print(f"  No proteins to plot for {output_path.name}")
        return

    h = figsize[1] if figsize else max(5, min(20, n_proteins * 0.2))

    g = sns.clustermap(
        data,
        cmap="RdBu_r",
        center=0,
        z_score=0,
        vmax=2,
        vmin=-2,
        metric="euclidean",
        method="ward",
        col_colors=col_colors,
        figsize=(12, h),
        xticklabels=True,
        yticklabels=False,
        dendrogram_ratio=(0.08, 0.08),
        cbar_pos=(0.98, 0.2, 0.02, 0.5),
    )

    if title:
        g.figure.suptitle(title, y=1.05, fontsize=20)

    g.ax_heatmap.set_xlabel("")
    g.ax_heatmap.set_ylabel("")
    g.ax_col_colors.set_title(None)
    g.ax_col_colors.set_ylabel("")
    g.ax_col_colors.set_xlabel("")
    g.ax_col_colors.set_yticks([])
    g.ax_col_colors.set_xticks([])

    g.cax.tick_params(labelrotation=0, labelsize=15)

    for ax in [g.ax_col_colors]:
        for patch in ax.collections:
            patch.set_edgecolor("black")
            patch.set_linewidth(1)

    plt.setp(g.ax_heatmap.get_yticklabels(), rotation=0, fontsize=3)
    plt.setp(g.ax_heatmap.get_xticklabels(), rotation=90, ha="right", fontsize=20)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    g.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close("all")


def _build_logFC_matrix(stats_dict):
    dfs = []

    for cl, stats in stats_dict.items():

        df = (
            stats[["UniProt", "log2FC"]]
            .set_index("UniProt")
            .rename(columns={"log2FC": cl})
        )

        dfs.append(df)

    # proteins as columns
    logFC_matrix = pd.concat(dfs, axis=1).T

    logFC_matrix.index.name = "cell_line"

    return logFC_matrix


def run_comparison_1_global(areas_norm, metadata, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    print("  [1/3] Global: DMSO vs Atorvastatin (all cell lines)")
    stats = _compute_de_all(areas_norm, metadata)
    stats.to_csv(out_dir / "stats_global.csv", index=False)

    _plot_pca(areas_norm, metadata, out_dir / "pca_global.png")

    # Heatmap of significant proteins
    sig_mask = (stats["p_value"] < P_VALUE_THRESHOLD) & (
        stats["log2FC"].abs() > LOG2FC_THRESHOLD
    )
    sig_prots = stats.loc[sig_mask, "UniProt"].tolist()
    print(len(sig_prots))
    if sig_prots:
        data = areas_norm[sig_prots].T  # proteins * samples
        col_colors = metadata.loc[data.columns, "drug_treatment"].map(DRUG_PALETTE)
        col_colors.name = "drug"
        _plot_heatmap(data, col_colors, out_dir / "heatmap_global.png")
    else:
        print("    No significant proteins for heatmap")


def run_comparison_2_per_cell_line(areas_norm, metadata, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    print("  [2/3] Per cell line: DMSO vs Atorvastatin")
    all_stats = {}

    for cl in CELL_LINES:
        cl_dir = out_dir / cl
        cl_dir.mkdir(parents=True, exist_ok=True)

        mask = metadata["cell_line"] == cl
        areas_cl = areas_norm.loc[mask]
        meta_cl = metadata.loc[mask]

        stats = _compute_de_per_cell_line(areas_norm, metadata, cl)
        stats.to_csv(cl_dir / "stats.csv", index=False)
        all_stats[cl] = stats

        sig_count = (
            (stats["p_value"] < P_VALUE_THRESHOLD)
            & (stats["log2FC"].abs() > LOG2FC_THRESHOLD)
        ).sum()
        print(f"    {cl}: {sig_count} DE proteins")

        # PCA (per cell line, colored by drug treatment)
        _plot_pca(
            areas_cl, meta_cl, cl_dir / "pca.png", hue="drug_treatment", style=None
        )

        # Volcano
        _plot_volcano(
            stats, cl_dir / "volcano.png", title=f"{cl} — DMSO vs Atorvastatin"
        )

        # Heatmap
        sig_mask = (stats["p_value"] < P_VALUE_THRESHOLD) & (
            stats["log2FC"].abs() > LOG2FC_THRESHOLD
        )
        sig_prots = stats.loc[sig_mask, "UniProt"].tolist()

        if sig_prots:
            data = areas_norm.loc[mask, sig_prots].T
            col_colors = meta_cl.loc[data.columns, "drug_treatment"].map(DRUG_PALETTE)
            col_colors.name = "drug"
            _plot_heatmap(data, col_colors, cl_dir / "heatmap.png")
        else:
            print(f"    {cl}: No significant proteins for heatmap")

    # Cross-cell-line logFC matrix
    merged = _build_logFC_matrix(all_stats)
    merged.to_csv(out_dir / "logFC_all_cell_lines.csv")

    return merged


def run_comparison_3_high_vs_low(areas_norm, metadata, merged_logFC, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    print("  [3/3] High vs Low responders")
    stats = _compute_de_high_vs_low(areas_norm, metadata)
    stats.to_csv(out_dir / "stats_high_vs_low.csv", index=False)

    sig_count = (
        (stats["p_value"] < P_VALUE_THRESHOLD)
        & (stats["log2FC"].abs() > LOG2FC_THRESHOLD)
    ).sum()
    print(f"    {sig_count} DE proteins (High vs Low)")

    _plot_volcano(stats, out_dir / "volcano.png", title="High vs Low Responders")

    # Two-quadrant heatmap: logFC per cell line, DE proteins from high-vs-low
    sig_mask = (stats["p_value"] < P_VALUE_THRESHOLD) & (
        stats["log2FC"].abs() > LOG2FC_THRESHOLD
    )
    sig_prots = stats.loc[sig_mask, "UniProt"].tolist()

    if sig_prots:
        data = merged_logFC.loc[:, sig_prots].T  # proteins * cell_lines

        col_colors = pd.DataFrame(
            {
                "response": pd.Series("low", index=merged_logFC.index).map(
                    RESPONSE_PALETTE
                )
            }
        )
        col_colors.loc[HIGH_RESPONDERS, "response"] = RESPONSE_PALETTE["high"]

        _plot_heatmap(data, col_colors, out_dir / "heatmap_high_vs_low.png")
    else:
        print("    No significant proteins for high-vs-low heatmap")

    return stats


def _plot_diann_scatter(stats_18, stats_25, out_dir):
    m18 = stats_18.set_index("UniProt")[["log2FC", "p_value"]]
    m25 = stats_25.set_index("UniProt")[["log2FC", "p_value"]]
    m18.columns = ["log2FC_18", "p_value_18"]
    m25.columns = ["log2FC_25", "p_value_25"]

    merged = m18.join(m25, how="outer")
    merged["log2FC_18"] = merged["log2FC_18"].fillna(0.01)
    merged["log2FC_25"] = merged["log2FC_25"].fillna(0.01)
    merged["p_value_18"] = merged["p_value_18"].fillna(1.0)
    merged["p_value_25"] = merged["p_value_25"].fillna(1.0)

    # Significance categories
    sig_18 = (merged["p_value_18"] < P_VALUE_THRESHOLD) & (
        merged["log2FC_18"].abs() > LOG2FC_THRESHOLD
    )
    sig_25 = (merged["p_value_25"] < P_VALUE_THRESHOLD) & (
        merged["log2FC_25"].abs() > LOG2FC_THRESHOLD
    )

    conditions = [
        (sig_18 & sig_25, "Both sig", "#6A0DAD"),  # purple
        (sig_18 & ~sig_25, "1.8 only", "#2196F3"),  # blue
        (~sig_18 & sig_25, "2.5 only", "#FF9800"),  # orange
        (~sig_18 & ~sig_25, "Neither", "#BDBDBD"),  # grey
    ]

    _, ax = plt.subplots(figsize=(10, 10))

    for mask, label, color in conditions:
        n = mask.sum()
        ax.scatter(
            merged.loc[mask, "log2FC_18"],
            merged.loc[mask, "log2FC_25"],
            color=color,
            alpha=0.6,
            s=230,
            edgecolor="black",
            linewidth=0.4,
            label=f"{label} ({n})",
        )

    # Diagonal
    lims = (
        max(
            merged["log2FC_18"].abs().max(),
            merged["log2FC_25"].abs().max(),
        )
        * 1.1
    )
    ax.plot([-lims, lims], [-lims, lims], "k--", linewidth=1, alpha=0.7)
    ax.axhline(0, color="gray", linewidth=1)
    ax.axvline(0, color="gray", linewidth=1)

    for line in ax.lines:
        line.set_color("black")
        line.set_linewidth(1.7)

    for patch in ax.patches:
        patch.set_edgecolor("black")
        patch.set_linewidth(2)

    for spine in ax.spines.values():
        spine.set_linewidth(1)
        spine.set_color("black")

    ax.set_xlabel("log₂FC — DIANN 1.8", fontsize=32)
    ax.set_ylabel("log₂FC — DIANN 2.5", fontsize=32)
    ax.legend(frameon=True, fontsize=20)
    ax.set_xlim(-lims, lims)
    ax.set_ylim(-lims, lims)
    plt.tick_params(axis="both", which="major", labelsize=30)
    plt.tight_layout()

    plt.savefig(out_dir / "scatter_diann_1.8_vs_2.5.png", dpi=300, bbox_inches="tight")
    plt.close()


def _plot_cv_boxplot(areas_imp_18, areas_imp_25, metadata, out_dir):
    def _compute_cv(areas_imp, metadata):
        linear = 2**areas_imp  # back-transform log2 -> linear
        linear["condition"] = (
            metadata.loc[linear.index, "cell_line"]
            + "_"
            + metadata.loc[linear.index, "drug_treatment"]
        )
        cv_rows = []
        for cond, group in linear.groupby("condition"):
            # group: 3 rows (replicates) * N proteins
            prot_data = group.drop(columns="condition")
            cv = prot_data.std(ddof=1) / prot_data.mean() * 100
            cv_rows.append(pd.DataFrame({"CV": cv, "condition": cond}))
        return pd.concat(cv_rows)

    cv_18 = _compute_cv(areas_imp_18, metadata)
    cv_18["version"] = "DIANN 1.8"
    cv_25 = _compute_cv(areas_imp_25, metadata)
    cv_25["version"] = "DIANN 2.5"

    cv_all = pd.concat([cv_18, cv_25])

    cond_order = [
        f"{cl}_{trt}" for cl in CELL_LINES for trt in ["DMSO", "Atorvastatin"]
    ]

    _, ax = plt.subplots(figsize=(22, 8))
    sns.boxplot(
        data=cv_all,
        x="condition",
        y="CV",
        hue="version",
        order=cond_order,
        palette={"DIANN 1.8": "#4DE3FD", "DIANN 2.5": "#F79000"},
        fliersize=1,
        linewidth=0.7,
        ax=ax,
    )
    ax.set_ylabel("CV (%)", fontsize=34)
    ax.set_xlabel("")

    ax.tick_params(axis="x", rotation=45, labelsize=10)
    ax.tick_params(axis="y", labelsize=24)

    for line in ax.lines:
        line.set_color("black")
        line.set_linewidth(1.7)

    for patch in ax.patches:
        patch.set_edgecolor("black")
        patch.set_linewidth(2)

    for spine in ax.spines.values():
        spine.set_linewidth(1)
        spine.set_color("black")

    ax.legend(frameon=True, fontsize=20, loc= "upper right")
    ax.tick_params(axis="x", rotation=90, labelsize=20)

    ax.set_ylim(0, cv_all["CV"].quantile(0.95) * 1.1)  # clip extreme outliers
    plt.tight_layout()

    plt.savefig(out_dir / "cv_boxplot.png", dpi=300, bbox_inches="tight")
    plt.close()

def _build_intensity_dataframe(areas_imp, metadata, stats_18, stats_25, group_name):

    mask = metadata["response_group"] == group_name
    areas_group = areas_imp.loc[mask]

    # Intensidad media de cada proteína
    intensity = areas_group.mean(axis=0)

    m18 = stats_18.set_index("UniProt")[["log2FC", "p_value"]]
    m25 = stats_25.set_index("UniProt")[["log2FC", "p_value"]]

    merged = pd.DataFrame(index=intensity.index)
    merged["intensity"] = intensity

    merged = merged.join(m18, how="left")
    merged = merged.join(m25, how="left", rsuffix="_25")

    merged = merged.rename(
        columns={
            "log2FC": "log2FC_18",
            "p_value": "p_value_18",
        }
    )

    merged["p_value_18"] = merged["p_value_18"].fillna(1)
    merged["p_value_25"] = merged["p_value_25"].fillna(1)

    merged["log2FC_18"] = merged["log2FC_18"].fillna(0)
    merged["log2FC_25"] = merged["log2FC_25"].fillna(0)

    sig18 = (
        (merged["p_value_18"] < P_VALUE_THRESHOLD)
        & (merged["log2FC_18"].abs() > LOG2FC_THRESHOLD)
    )

    sig25 = (
        (merged["p_value_25"] < P_VALUE_THRESHOLD)
        & (merged["log2FC_25"].abs() > LOG2FC_THRESHOLD)
    )

    merged["category"] = "Neither"
    merged.loc[sig18 & ~sig25, "category"] = "1.8 only"
    merged.loc[~sig18 & sig25, "category"] = "2.5 only"
    merged.loc[sig18 & sig25, "category"] = "Both"

    return merged

def _plot_intensity_histogram(df, version_name, output_path):

    colors = {
        #"Neither": "#BDBDBD",
        "1.8 only": "#2196F3",
        "2.5 only": "#FF9800",
        "Both": "#6A0DAD",
    }

    order = [
        #"Neither",
        "1.8 only",
        "2.5 only",
        "Both",
    ]

    data = [
        df.loc[df["category"] == cat, "intensity"]
        for cat in order
    ]

    fig, ax = plt.subplots(figsize=(9,6))

    plt.hist(
        data,
        bins=10,
        stacked=True,
        color=[colors[c] for c in order],
        edgecolor="black",
        linewidth=1,
        label=order,
    )

    plt.xlabel("Mean log2 intensity", fontsize=23)
    plt.ylabel("Number of proteins", fontsize=23)
    plt.title(version_name, fontsize=25)
    ax.tick_params(axis="both", which="major", labelsize=20, length=6, width=1.5)

    ax.legend(
        fontsize=20,
        title_fontsize=20,
        bbox_to_anchor=(1.05,1),
        loc="upper left"
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=600)
    plt.close()



def _plot_logFC_pca(logFC_matrix, metadata, output_path):

    X = StandardScaler().fit_transform(logFC_matrix)

    pca = PCA(n_components=2)
    pcs = pca.fit_transform(X)

    pca_df = pd.DataFrame(
        pcs,
        columns=["PC1", "PC2"],
        index=logFC_matrix.index
    )

    pca_df["cell_line"] = pca_df.index


    # colores únicos para cada línea celular
    palette = {
        cl: color
        for cl, color in zip(
            CELL_LINES,
            sns.color_palette("tab10", len(CELL_LINES))
        )
    }


    fig, ax = plt.subplots(figsize=(10,8))

    sns.scatterplot(
        data=pca_df,
        x="PC1",
        y="PC2",
        hue="cell_line",
        palette=palette,
        s=260,
        edgecolor="k",
        linewidth=1,
        ax=ax
    )

    ax.set_xlabel(
        f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)",
        fontsize=35, labelpad=5
    )

    ax.set_ylabel(
        f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)",
        fontsize=35, labelpad=5
    )
    ax.tick_params(axis="both", which="major", labelsize=20, length=6, width=1.5)


    ax.legend(
        title="Cell line",
        fontsize=24,
        title_fontsize=24,
        bbox_to_anchor=(1.05,1),
        loc="upper left"
    )


    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=600,
        bbox_inches="tight"
    )

    plt.close()

if __name__ == "__main__":
    np.random.seed(RANDOM_SEED)

    results = {}  # version -> {areas_imp, stats_high_vs_low}

    for version in DIANN_VERSIONS:
        print(f"\n{'=' * 60}")
        print(f"  {version}")
        print(f"{'=' * 60}")

        data_dir = SCRIPT_DIR / "data" / version
        output_dir = SCRIPT_DIR / "output" / version

        areas, metadata, annotation = _load_data(data_dir)
        areas_norm, areas_imp = _normalize_data(areas, annotation)

        # 1) Global: DMSO vs Atorvastatin
        run_comparison_1_global(areas_norm, metadata, output_dir / "global")

        # 2) Per cell line: DMSO vs Atorvastatin
        merged_logFC = run_comparison_2_per_cell_line(
            areas_norm, metadata, output_dir / "per_cell_line"
        )
        _plot_logFC_pca(
        merged_logFC,
        metadata,
        output_dir / "per_cell_line" / "pca_logFC.png"
        )

        # 3) High vs Low responders
        stats_hl = run_comparison_3_high_vs_low(
            areas_norm, metadata, merged_logFC, output_dir / "high_vs_low"
        )

        results[version] = {
            "areas_imp": areas_imp,
            "stats_hl": stats_hl,
        }

    cross_dir = SCRIPT_DIR / "output" / "cross_version"
    cross_dir.mkdir(parents=True, exist_ok=True)

    _plot_diann_scatter(
        results["DIANN1.8"]["stats_hl"],
        results["DIANN2.5"]["stats_hl"],
        cross_dir,
    )

    _plot_cv_boxplot(
        results["DIANN1.8"]["areas_imp"],
        results["DIANN2.5"]["areas_imp"],
        metadata,
        cross_dir,
    )


    for version in ["DIANN1.8", "DIANN2.5"]:
        for group in ["high", "low"]:

            df = _build_intensity_dataframe(
                results[version]["areas_imp"],
                metadata,
                results["DIANN1.8"]["stats_hl"],
                results["DIANN2.5"]["stats_hl"],
                group,
            )

            _plot_intensity_histogram(
                df,
                f"{version} — {group.upper()} responders",
                cross_dir / f"hist_{version}_{group}.png"
            )