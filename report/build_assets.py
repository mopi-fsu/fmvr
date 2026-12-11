"""Rebuild the report's vector figures from the project summaries."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
STUDIES = RESULTS / "rq2_age_visual"
SEEDS = STUDIES / "three_seeds"
ROUTING = RESULTS / "familiarity_routing"
OUT = HERE / "figures"
INK = "#232c36"
TEXT = "#597189"
IMAGE = "#087c73"
AGE = "#a25b21"
GRAY = "#b9c2ca"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.045)
    plt.close(fig)


def rqs():
    cv = pd.read_csv(RESULTS / "rq1/separability.csv").set_index("space")
    hold = pd.read_csv(STUDIES / "rq1_temporal_placebo.csv").set_index("variant")
    fields = [
        ("Cross-validation:\nadd image to text + metadata",
         cv.loc["meta+text+image", ["vs_meta+text_diff", "vs_meta+text_ci_lo", "vs_meta+text_ci_hi"]]),
        ("Later customers:\nadd image to text + metadata",
         hold.loc["real_minus_text", ["balanced_accuracy_delta", "ci95_low", "ci95_high"]]),
        ("Later customers:\nreal versus shuffled images",
         hold.loc["real_minus_shuffled_image", ["balanced_accuracy_delta", "ci95_low", "ci95_high"]]),
    ]
    fig, ax = plt.subplots(figsize=(3.46, 2.45))
    for i, (label, numbers) in enumerate(fields):
        val, low, high = 100 * numbers.to_numpy(dtype=float)
        ax.errorbar(val, i, xerr=[[val - low], [high - val]], fmt="o", color=IMAGE, capsize=3)
        ax.text(-.47, i - .19, label, fontsize=8, va="bottom")
    ax.axvline(0, color=GRAY, zorder=0)
    ax.set(xlim=(-.55, 2.65), ylim=(2.45, -.75), yticks=[],
           xlabel="Balanced accuracy difference (percentage points)")
    ax.spines["left"].set_visible(False)
    save(fig, "age_evidence")


def history():
    d = pd.read_csv(SEEDS / "factorial_paired.csv")
    counts = d[d["contrast"].eq("age_gain_multimodal")].set_index("group")["buyer_weeks"]
    groups = ["0", "1-4", "5+"]
    fig, ax = plt.subplots(figsize=(3.46, 1.75))
    vals = counts[groups] / counts["all"] * 100
    bars = ax.barh(groups, vals, color=[GRAY, AGE, TEXT], height=.62)
    for bar, v, n in zip(bars, vals, counts[groups]):
        ax.text(v + 1.4, bar.get_y() + bar.get_height() / 2, f"{v:.1f}% ({n:,})", va="center", fontsize=8)
    ax.set(xlim=(0, 108), xlabel="Share of evaluated buyer-weeks (%)")
    ax.invert_yaxis()
    ax.xaxis.set_ticks([0, 20, 40, 60, 80, 100])
    ax.spines["left"].set_visible(False)
    save(fig, "history")


def ablation():
    d = pd.read_csv(SEEDS / "factorial_paired.csv")
    groups = ["all", "0", "1-4", "5+"]
    fig, ax = plt.subplots(figsize=(3.46, 2.13))
    for contrast, color, offset, name in [
        ("image_gain_global", IMAGE, -.12, "Add images to global prior"),
        ("age_gain_multimodal", AGE, .12, "Use age-conditioned prior"),
    ]:
        rows = d[d["contrast"].eq(contrast)].set_index("group").loc[groups]
        v = rows["delta"].to_numpy() * 1e4
        lo = rows["ci95_lo"].to_numpy() * 1e4
        hi = rows["ci95_hi"].to_numpy() * 1e4
        ax.errorbar(v, np.arange(4) + offset, xerr=[v - lo, hi - v], fmt="o",
                    capsize=2.5, color=color, label=name, markersize=4)
    ax.axvline(0, color=GRAY, zorder=0)
    ax.set(yticks=np.arange(4), yticklabels=["All", "0", "1-4", "5+"], xlabel=r"MAP@12 difference ($10^{-4}$)")
    ax.set_ylim(3.45, -.42)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), fontsize=7.2, frameon=False)
    save(fig, "rank_ablation")


def weights():
    d = pd.read_csv(SEEDS / "gated_mean_sd.csv", dtype={"model": str})
    d = d[d["scope"].eq("pooled")].set_index("model")
    fixed = d.drop(index="tuned").copy()
    fixed.index = fixed.index.astype(float)
    fixed = fixed.sort_index()
    fig, ax = plt.subplots(figsize=(3.46, 1.86))
    ax.errorbar(fixed.index, fixed.mean_map12, fixed.sd_map12, fmt="o-", color=AGE,
                capsize=3, label="Fixed weights")
    ax.axhline(d.loc["tuned", "mean_map12"], color=TEXT, ls="--", label="Validation-tuned mean")
    ax.set(xticks=fixed.index, xlabel="Age weight in cohort prior", ylabel="MAP@12",
           ylim=(.03616, .03723))
    ax.legend(frameon=False, fontsize=7.3, loc="lower center", bbox_to_anchor=(.5, 1), ncol=2)
    save(fig, "weight_sensitivity")


def latex_table(filename, layout, header, *sections):
    lines = [rf"\begin{{tabular}}{{@{{}}{layout}@{{}}}}", r"\toprule",
             " & ".join(header) + r" \\"]
    for rows in sections:
        lines.append(r"\midrule")
        lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (OUT / filename).write_text("\n".join(lines) + "\n")


def routing_tables():
    models = {
        "global_text": "Text and behavior",
        "global_visgate": "Text + VisGate",
        "global_multimodal": "Ungated photos",
        "ungated_hybrid": "Ungated photos + VisGate",
        "routed_hybrid": "Familiarity-routed hybrid (M2)",
        "masked_photo": "Familiarity-masked photos (M1)",
    }
    weekly = pd.read_csv(ROUTING / "weekly.csv").query("segment == 'all'")
    weekly = weekly.groupby(["week", "method"])["map12"].agg(map12="mean", seed_sd="std")
    summary = pd.read_csv(ROUTING / "summary.csv")
    pooled = summary.query("segment == 'all'").set_index("method")
    columns = [weekly.xs(week) for week in weekly.index.get_level_values("week").unique()]
    columns.append(pooled)

    def render(column, model):
        ordered = column["map12"].sort_values(ascending=False)
        mean, sd = (f"{column.loc[model, key]:.6f}".lstrip("0") for key in ("map12", "seed_sd"))
        cell = rf"$ {mean}\pm{sd} $"
        if model == ordered.index[0]:
            return rf"$\boldsymbol{{{mean}\pm{sd}}}$"
        if model == ordered.index[1]:
            return rf"\underline{{{cell}}}"
        return cell

    rows = [[label, *(render(column, model) for column in columns)] for model, label in models.items()]
    gains = ["M1 vs. best alternative"]
    for column in columns:
        means = column["map12"]
        gain = 100 * (means["masked_photo"] / means.drop("masked_photo").max() - 1)
        gains.append(rf"{gain:+.2f}\%")
    latex_table("routing_table.tex", "lccccc",
                ["Ranker", "Aug. 12", "Aug. 26", "Sep. 9", "Sep. 16", r"Pooled $\uparrow$"], rows, [gains])

    coverage = pd.read_csv(STUDIES / "visual_discovery" / "coverage.csv").set_index("segment")
    by_type = summary.set_index(["segment", "method"])
    diagnostic = pd.read_csv(ROUTING / "diagnostic" / "metrics.csv").set_index(["metric", "arm"])
    arms = ["global_text", "global_multimodal", "masked_photo"]
    purchase_rows = []
    for segment, label in [("exact_repeat", "Exact repeat"),
                           ("familiar_product_variant", "Familiar variant"),
                           ("new_product_family", "New family")]:
        values = [f"{by_type.loc[(segment, arm), 'map12']:.6f}".lstrip("0") for arm in arms]
        purchase_rows.append([label, f"{coverage.loc[segment, 'candidate_recall']:.1%}".replace("%", r"\%"), *values])
    discovery_rows = []
    for metric, label in [("new_family_hit_rate12", "New-family hit rate"),
                          ("unexpected_hit_rate12", "Pop.-relative discovery")]:
        values = [f"{100 * diagnostic.loc[(metric, arm), 'mean']:.3f}" + r"\%" for arm in arms]
        discovery_rows.append([label, "--", *values])
    latex_table("familiarity_table.tex", "lrrrr",
                ["Outcome", "Retrieved", "Text", "Photos", "M1"], purchase_rows, discovery_rows)


def result_tables():
    results = pd.read_csv(SEEDS / "factorial_mean_sd.csv").set_index(["model", "scope"])
    scopes = ["2020-08-12", "2020-08-26", "2020-09-09", "2020-09-16", "pooled"]
    models = {
        "global_text": "Global + text",
        "age_text": "Age + text",
        "age_multimodal": "Age + text and image",
        "global_multimodal": "Global + text and image",
    }
    rows = []
    for model, name in models.items():
        row = [name]
        for scope in scopes:
            cell = results.loc[(model, scope)]
            mean, sd = (f"{cell[key]:.6f}".lstrip("0") for key in ("mean_map12", "sd_map12"))
            entry = rf"$ {mean}\pm{sd} $"
            if scope == "pooled" and model == "age_multimodal":
                entry = rf"\underline{{{entry}}}"
            if scope == "pooled" and model == "global_multimodal":
                entry = rf"\textbf{{{mean} $\boldsymbol{{\pm}}$ {sd}}}"
            row.append(entry)
        rows.append(row)
    gains = [["Gain vs. global text"], ["Gain vs. best alternative"]]
    for scope in scopes:
        means = results.xs(scope, level="scope").loc[list(models), "mean_map12"]
        image = means["global_multimodal"]
        refs = (means["global_text"], means.drop("global_multimodal").max())
        for row, ref in zip(gains, refs):
            row.append(f"{100 * (image / ref - 1):.2f}" + r"\%")
    latex_table("factorial_table.tex", "lccccc",
                ["Prior and modalities", "Aug. 12", "Aug. 26", "Sep. 9", "Sep. 16", r"Pooled \mapk $\uparrow$"],
                rows, gains)

    rows = []
    for key, title in [
        ("pop", "Last-week popularity"), ("rep_pop", "Repeat then popularity"),
        ("lightgcn_r_rp", "LightGCN +R"), ("vbpr_mm_rp", "VBPR +R"),
        ("sasrec_rp", "SASRec +R"), ("missrec_rp", "MISSRec +R"), ("hstu_rp", "HSTU +R"),
    ]:
        path = RESULTS / "backbone" / f"bl_{key}.json"
        scores = json.loads(path.read_text())["test"]
        values = [f"{scores[m]:.5f}".lstrip("0") for m in ("MAP", "R", "HR")]
        if key == "hstu_rp":
            values[0] = rf"\underline{{{values[0]}}}"
        rows.append([title, *values])
    last = f"{results.loc[('global_multimodal', '2020-09-16'), 'mean_map12']:.5f}".lstrip("0")
    rows.append(["Global text and image", rf"\textbf{{{last}}}", "--", "--"])
    latex_table("baseline_table.tex", "lrrr",
                ["Model", r"\mapk $\uparrow$", r"\rk $\uparrow$", r"\hb $\uparrow$"], rows)

    d = pd.read_csv(STUDIES / "matched_budget_retrieval.csv")
    totals = d.groupby(["method", "candidate_cap"])[["retrieved_pairs", "target_pairs"]].sum()
    recall = totals["retrieved_pairs"] / totals["target_pairs"] * 100
    rows = []
    for key, label, style in [
        ("nonvisual", "Nonvisual sources", r"\textbf"),
        ("visual_neighbors", "Add visual neighbors", ""),
        ("visual_neighbors_and_age_trending", "Add visual neighbors and age trends", r"\underline"),
    ]:
        vals = [f"{recall.loc[(key, cap)]:.2f}" for cap in (100, 170)]
        rows.append([label, *[f"{style}{{{val}}}" if style else val for val in vals]])
    latex_table("retrieval_table.tex", "lrr", ["Fused sources", "Cap 100", "Cap 170"], rows)

    records = pd.read_csv(HERE / "rcc_resources.csv")
    factorial = records["job"].str.startswith(("13385343_", "13386164_"))
    routing = pd.read_csv(HERE / "routing_resources.csv")
    groups = [records[factorial], records[~factorial], routing]
    rows = [
        ["Fold--seed jobs", *[str(len(group)) for group in groups]],
        ["CPU cores allocated", *[str(group["cpus"].unique().item()) for group in groups]],
    ]
    for label, column, divisor in [("Wall time, min", "seconds", 60),
                                    ("Peak memory, GiB", "max_rss_kib", 1024**2)]:
        values = [group[column] / divisor for group in groups]
        rows.append([label, *[rf"\shortstack[r]{{{v.median():.1f}\\{{[{v.min():.1f}, {v.max():.1f}]}}}}" for v in values]])
    latex_table("cost_table.tex", "lrrr", ["Statistic", "Factorial", "Sparse", "Routing"], rows)


def reranker_table():
    path = RESULTS / "tabm_reranking_pilot" / "summary_3_seeds.csv"
    results = pd.read_csv(path).set_index("method")
    rows = []
    for model, label in [("lightgbm", "LightGBM"), ("tabm", "TabM")]:
        row = [label]
        for arm in ("ungated", "m1"):
            score = results.loc[f"{model}_{arm}"]
            mean = f"{score['mean_map12']:.6f}".lstrip("0")
            seed_sd = f"{score['seed_sd']:.6f}".lstrip("0")
            row.append(rf"$ {mean}\pm{seed_sd} $")
        rows.append(row)
    latex_table("tabm_table.tex", "lcc", ["Reranker", "Ungated", "M1"], rows)


def stage_one_table():
    weighted = RESULTS / "weighted_retrieval"
    compact_scores = pd.read_csv(weighted / "ranking.csv").query("week == 'pooled'").set_index("method")
    coverage = pd.read_csv(weighted / "coverage.csv").groupby("mode").sum(numeric_only=True)
    cohorts = [json.loads((STUDIES / "visual_discovery" / f"{week}_s0.json").read_text())
               for week in ("2020-09-09", "2020-09-16")]
    archive_sizes = [json.loads((ROUTING / "folds" / f"{c['week']}_s0.json").read_text())["candidates"]
                     for c in cohorts]
    new_family = "new_product_family"

    def metrics(study, label, pairs, overall, new, score):
        return [study, label, f"{pairs / score['buyer_weeks']:.1f}", f"{overall:.2%}".replace("%", r"\%"),
                f"{new:.2%}".replace("%", r"\%"), f"{score['ap_new_product_family']:.6f}",
                f"{score['MAP']:.6f}"]

    compact = []
    for method, hits, label, study in (("baseline", "base_hits", "Equal-weight fusion", "Source weights"),
                                       ("revised", "revised_hits", "Tuned compact pool", "")):
        overall = coverage.loc["all", hits] / coverage.loc["all", "target_pairs"]
        new = coverage.loc[new_family, hits] / coverage.loc[new_family, "target_pairs"]
        compact.append(metrics(study, label, coverage.loc["all", "candidates"], overall, new,
                               compact_scores.loc[method]))
    original_hits = sum(sum(c["in_pool"].values()) for c in cohorts)
    original_new = sum(c["in_pool"][new_family] for c in cohorts)
    compact.append(metrics("", "Uncapped original pool", sum(archive_sizes),
                           original_hits / coverage.loc["all", "target_pairs"],
                           original_new / coverage.loc[new_family, "target_pairs"],
                           compact_scores.loc["original_m1"]))

    sections = [compact]
    for directory, study, methods in (
        ("unfamiliar_slots", "Fixed familiar slots", (("popularity", "Popularity"),
            ("behavior", "Popularity + co-purchase"), ("photo", "Popularity + co-purchase + photos"))),
        ("expanded_exploration", "Pool size and rules", (("photo170", "Popularity + photos (170)"),
            ("photo250", "Popularity + photos (250)"), ("explore250", "Plus department and family rules"))),
        ("hybrid_exploration", "Shared compact core", (("multisource250", "Multi-source fill"),
            ("hybrid250", "Personalized visual fill"))),
    ):
        base = RESULTS / directory
        recall = pd.read_csv(base / "retrieval_summary.csv").query("week == 'pooled'").set_index("method")
        scores = pd.read_csv(base / "ranking.csv").query("week == 'pooled'").set_index("method")
        sections.append([
            metrics(study if i == 0 else "", label, recall.loc[name, "candidates"],
                    recall.loc[name, "overall_recall"], recall.loc[name, "unfamiliar_recall"],
                    scores.loc[name].rename(index={"buyers": "buyer_weeks"}))
            for i, (name, label) in enumerate(methods)
        ])
    header = ["Study", "Candidate policy", r"\shortstack{Mean\rule{0pt}{1.5ex}\\pool size}",
              r"\shortstack{All-purchase\\recall}", r"\shortstack{New-family\\recall}",
              r"\shortstack{New-family\\\mapk}", r"\shortstack{Overall\\\mapk}"]
    latex_table("stage_one_table.tex", "llrrrrr", header, *sections)


def main():
    OUT.mkdir(exist_ok=True)
    for make in (rqs, history, ablation, weights):
        make()
    result_tables()
    routing_tables()
    reranker_table()
    stage_one_table()


if __name__ == "__main__":
    main()
