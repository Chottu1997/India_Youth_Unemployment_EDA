"""
visualizer.py
-------------
Generates all 8 visualisations (static + interactive) for the project.

Visualisation catalogue:
  Fig 1 - National Youth Unemployment Trend (2015-2026) - line chart
  Fig 2 - State-wise Heatmap (state x year)             - seaborn heatmap
  Fig 3 - Gender Gap Trend                              - dual-line chart
  Fig 4 - Urban vs Rural Unemployment                   - filled area chart
  Fig 5 - Sector Skill Deficit - Horizontal Bar         - Matplotlib bar
  Fig 6 - Correlation Heatmap (macro indicators)        - seaborn heatmap
  Fig 7 - Forecast Chart (2015-2028 with CI band)       - Matplotlib
  Fig 8 - Plotly Treemap: Sector Opportunity Score      - interactive HTML
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
try:
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

PALETTE = {
    "primary":    "#1B4F72",
    "secondary":  "#2E86AB",
    "accent":     "#E84855",
    "warn":       "#F4A261",
    "success":    "#2A9D8F",
    "bg":         "#F8F9FA",
    "grid":       "#E0E0E0",
    "text":       "#212529",
    "male":       "#2E86AB",
    "female":     "#E84855",
    "urban":      "#1B4F72",
    "rural":      "#2A9D8F",
    "historical": "#2E86AB",
    "forecast":   "#E84855",
    "ci":         "#F4A261",
}
FONT_TITLE = {"fontsize": 14, "fontweight": "bold", "color": PALETTE["text"]}
FONT_AXIS  = {"fontsize": 11, "color": "#555555"}
FONT_TICK  = {"labelsize": 9,  "labelcolor": "#555555"}
FIG_SIZE   = (11, 6)
DPI        = 150


def _style_ax(ax, title, xlabel="", ylabel=""):
    ax.set_facecolor(PALETTE["bg"])
    ax.set_title(title, pad=14, **FONT_TITLE)
    if xlabel:
        ax.set_xlabel(xlabel, **FONT_AXIS)
    if ylabel:
        ax.set_ylabel(ylabel, **FONT_AXIS)
    ax.tick_params(**FONT_TICK)
    ax.grid(axis="y", color=PALETTE["grid"], linestyle="--", linewidth=0.6, alpha=0.8)
    ax.spines[["top", "right"]].set_visible(False)


def _save(fig, path: Path, name: str):
    path.mkdir(parents=True, exist_ok=True)
    fp = path / name
    fig.savefig(fp, dpi=DPI, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    logger.info("Saved: %s", fp)
    return fp


def fig1_national_trend(trend: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax1 = plt.subplots(figsize=FIG_SIZE, facecolor=PALETTE["bg"])

    ax1.plot(trend["year"], trend["youth_unemployment_rate"],
             color=PALETTE["primary"], lw=2.5, marker="o", ms=5, label="Youth Unemployment %")
    ax1.plot(trend["year"], trend["total_unemployment_rate"],
             color=PALETTE["secondary"], lw=2, ls="--", marker="s", ms=4,
             label="Total Unemployment %")
    ax1.fill_between(trend["year"], trend["youth_unemployment_rate"],
                     trend["total_unemployment_rate"],
                     alpha=0.10, color=PALETTE["primary"])

    ax2 = ax1.twinx()
    if "gdp_growth_pct" in trend.columns:
        ax2.bar(trend["year"], trend["gdp_growth_pct"], alpha=0.25,
                color=PALETTE["success"], label="GDP Growth %")
        ax2.set_ylabel("GDP Growth (%)", **FONT_AXIS)
        ax2.tick_params(**FONT_TICK)
        ax2.spines[["top"]].set_visible(False)

    _style_ax(ax1, "India Youth Unemployment vs GDP Growth (2015-2026)", "Year", "Unemployment Rate (%)")
    ax1.set_xticks(trend["year"])
    ax1.xaxis.set_tick_params(rotation=45)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8, framealpha=0.8)

    peak_idx = trend["youth_unemployment_rate"].idxmax()
    peak_yr  = trend.loc[peak_idx, "year"]
    peak_val = trend.loc[peak_idx, "youth_unemployment_rate"]
    ax1.annotate(f"Peak: {peak_val:.1f}%",
                 xy=(peak_yr, peak_val),
                 xytext=(peak_yr + 0.5, peak_val + 1.5),
                 fontsize=8, color=PALETTE["accent"],
                 arrowprops=dict(arrowstyle="->", color=PALETTE["accent"], lw=1.2))

    return _save(fig, out_dir, "fig1_national_trend.png")


def fig2_state_heatmap(heatmap_data: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(14, 9), facecolor=PALETTE["bg"])
    cmap = sns.diverging_palette(220, 20, as_cmap=True)
    sns.heatmap(
        heatmap_data, ax=ax, cmap=cmap, annot=True, fmt=".1f",
        linewidths=0.4, linecolor="#dddddd",
        cbar_kws={"label": "Youth Unemployment Rate (%)"},
        annot_kws={"size": 7},
    )
    ax.set_title("State-wise Youth Unemployment Rate Heatmap (2015-2026)", pad=14, **FONT_TITLE)
    ax.set_xlabel("Year", **FONT_AXIS)
    ax.set_ylabel("State", **FONT_AXIS)
    ax.tick_params(**FONT_TICK)
    plt.tight_layout()
    return _save(fig, out_dir, "fig2_state_heatmap.png")


def fig3_gender_gap(gender_data: pd.DataFrame, out_dir: Path) -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), facecolor=PALETTE["bg"])
    fig.suptitle("Gender Disparity in Youth Unemployment (2015-2026)",
                 fontsize=14, fontweight="bold", color=PALETTE["text"])

    if "male_rate" in gender_data.columns:
        ax1.plot(gender_data["year"], gender_data["male_rate"],
                 color=PALETTE["male"], lw=2.5, marker="o", ms=5, label="Male")
    if "female_rate" in gender_data.columns:
        ax1.plot(gender_data["year"], gender_data["female_rate"],
                 color=PALETTE["female"], lw=2.5, marker="^", ms=5, label="Female")
        if "male_rate" in gender_data.columns:
            ax1.fill_between(gender_data["year"],
                             gender_data["male_rate"], gender_data["female_rate"],
                             alpha=0.12, color=PALETTE["warn"], label="Gap region")
    _style_ax(ax1, "Male vs Female Unemployment Rate", "Year", "Unemployment Rate (%)")
    ax1.legend(fontsize=9)
    ax1.set_xticks(gender_data["year"])
    ax1.xaxis.set_tick_params(rotation=45)

    if "gap" in gender_data.columns:
        colors = [PALETTE["primary"] if g >= 0 else PALETTE["female"] for g in gender_data["gap"]]
        ax2.bar(gender_data["year"], gender_data["gap"], color=colors, alpha=0.85, width=0.6)
        ax2.axhline(0, color=PALETTE["text"], lw=1, ls="--")
    _style_ax(ax2, "Gender Gap (Male - Female)", "Year", "Gap (pp)")
    ax2.set_xticks(gender_data["year"])
    ax2.xaxis.set_tick_params(rotation=45)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return _save(fig, out_dir, "fig3_gender_gap.png")


def fig4_urban_rural(ur_data: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=FIG_SIZE, facecolor=PALETTE["bg"])

    if "Urban" in ur_data.columns:
        ax.plot(ur_data["year"], ur_data["Urban"],
                color=PALETTE["urban"], lw=2.5, marker="o", ms=5, label="Urban")
        ax.fill_between(ur_data["year"], ur_data["Urban"], alpha=0.25, color=PALETTE["urban"])
    if "Rural" in ur_data.columns:
        ax.plot(ur_data["year"], ur_data["Rural"],
                color=PALETTE["rural"], lw=2.5, marker="s", ms=5, label="Rural")
        ax.fill_between(ur_data["year"], ur_data["Rural"], alpha=0.25, color=PALETTE["rural"])

    _style_ax(ax, "Urban vs Rural Youth Unemployment Disparity (2015-2026)",
              "Year", "Unemployment Rate (%)")
    ax.set_xticks(ur_data["year"])
    ax.xaxis.set_tick_params(rotation=45)
    ax.legend(fontsize=10, loc="upper left")

    if "disparity" in ur_data.columns:
        max_idx = ur_data["disparity"].abs().idxmax()
        ax.annotate(
            f"Max gap: {ur_data.loc[max_idx, 'disparity']:.1f}pp\n({ur_data.loc[max_idx, 'year']})",
            xy=(ur_data.loc[max_idx, "year"], ur_data.loc[max_idx, "Urban"]),
            xytext=(ur_data.loc[max_idx, "year"] - 1.2, ur_data.loc[max_idx, "Urban"] + 2),
            fontsize=8, color=PALETTE["accent"],
            arrowprops=dict(arrowstyle="->", color=PALETTE["accent"]),
        )
    return _save(fig, out_dir, "fig4_urban_rural.png")


def fig5_sector_skill_deficit(sector_data: pd.DataFrame, out_dir: Path) -> Path:
    df = sector_data.sort_values("avg_skill_deficit", ascending=True)
    colors = [PALETTE["accent"] if v > 0.3 else
              PALETTE["warn"]   if v > 0.1 else PALETTE["success"]
              for v in df["avg_skill_deficit"]]

    fig, ax = plt.subplots(figsize=(11, 7), facecolor=PALETTE["bg"])
    bars = ax.barh(df["sector"], df["avg_skill_deficit"],
                   color=colors, alpha=0.88, height=0.65, edgecolor="white")

    for bar, val in zip(bars, df["avg_skill_deficit"]):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", ha="left", fontsize=8.5, color=PALETTE["text"])

    ax.axvline(0, color=PALETTE["text"], lw=0.8, ls="--", alpha=0.5)
    _style_ax(ax, "Sector-wise Skill Deficit Score\nPositive = Demand exceeds supply",
              "Skill Deficit Score", "Industry Sector")
    ax.grid(axis="x", color=PALETTE["grid"], linestyle="--", linewidth=0.6, alpha=0.8)
    ax.grid(axis="y", visible=False)

    legend_elements = [
        mpatches.Patch(color=PALETTE["accent"], label="Critical (>0.30)"),
        mpatches.Patch(color=PALETTE["warn"],   label="High (0.10-0.30)"),
        mpatches.Patch(color=PALETTE["success"],label="Moderate (<0.10)"),
    ]
    ax.legend(handles=legend_elements, fontsize=9, loc="lower right")
    plt.tight_layout()
    return _save(fig, out_dir, "fig5_sector_skill_deficit.png")


def fig6_correlation_heatmap(corr_matrix: pd.DataFrame, out_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 8), facecolor=PALETTE["bg"])
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(
        corr_matrix, ax=ax, mask=mask, cmap=cmap,
        annot=True, fmt=".2f", vmin=-1, vmax=1, center=0,
        square=True, linewidths=0.5, cbar_kws={"shrink": 0.8},
        annot_kws={"size": 9},
    )
    ax.set_title("Correlation Matrix: Macro Indicators vs Youth Unemployment", pad=14, **FONT_TITLE)
    ax.tick_params(**FONT_TICK)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right", fontsize=8.5)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8.5)
    plt.tight_layout()
    return _save(fig, out_dir, "fig6_correlation_heatmap.png")


def fig7_forecast(forecast_result: dict, out_dir: Path) -> Path:
    combined = forecast_result["combined"]
    metrics  = forecast_result["metrics"]

    hist  = combined[combined["type"] == "Historical"]
    fcast = combined[combined["type"] == "Forecast"]

    fig, ax = plt.subplots(figsize=FIG_SIZE, facecolor=PALETTE["bg"])

    ax.plot(hist["year"], hist["rate"],
            color=PALETTE["historical"], lw=2.5, marker="o", ms=5, label="Historical")
    ax.plot(fcast["year"], fcast["rate"],
            color=PALETTE["forecast"], lw=2.5, ls="--", marker="D", ms=6, label="Forecast")

    mae = metrics["mae"]
    ax.fill_between(fcast["year"],
                    fcast["rate"] - mae * 1.5,
                    fcast["rate"] + mae * 1.5,
                    alpha=0.2, color=PALETTE["ci"], label=f"+/-1.5 MAE band")

    ax.axvline(x=hist["year"].max() + 0.5, color=PALETTE["grid"], lw=1.5, ls=":", alpha=0.9)
    ax.text(hist["year"].max() + 0.6, combined["rate"].max() * 0.95,
            "Forecast ->", fontsize=8.5, color="#777777")

    _style_ax(ax,
              f"National Youth Unemployment Forecast (2015-2028)\n"
              f"Linear Regression  |  R2={metrics['r2']:.3f}  |  MAE={metrics['mae']:.2f}pp",
              "Year", "Youth Unemployment Rate (%)")
    ax.set_xticks(combined["year"].unique())
    ax.xaxis.set_tick_params(rotation=45)
    ax.legend(fontsize=9, loc="upper right")

    last_yr   = fcast["year"].max()
    last_rate = fcast.loc[fcast["year"] == last_yr, "rate"].values[0]
    ax.annotate(f"{last_rate:.1f}%",
                xy=(last_yr, last_rate),
                xytext=(last_yr - 1, last_rate + 1.5),
                fontsize=9, color=PALETTE["forecast"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["forecast"]))

    return _save(fig, out_dir, "fig7_forecast.png")


def fig8_plotly_treemap(opportunity: pd.DataFrame, out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not PLOTLY_AVAILABLE:
        logger.warning("plotly not installed — generating matplotlib fallback for Fig 8")
        df = opportunity.sort_values("opportunity_score", ascending=True)
        color_map = {"Critical": "#E84855", "High": "#F4A261", "Medium": "#2A9D8F"}
        colors = [color_map.get(p, "#aaaaaa") for p in df["priority"]]
        fig, ax = plt.subplots(figsize=(11, 7), facecolor=PALETTE["bg"])
        bars = ax.barh(df["sector"], df["opportunity_score"], color=colors, alpha=0.88,
                       height=0.65, edgecolor="white")
        for bar, val in zip(bars, df["opportunity_score"]):
            ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}", va="center", fontsize=8.5, color=PALETTE["text"])
        _style_ax(ax, "Sector Opportunity Score (Priority Ranking)\n"
                  "Critical = highest investment/skilling priority", "Score", "Sector")
        ax.grid(axis="x", color=PALETTE["grid"], ls="--", lw=0.6, alpha=0.8)
        ax.grid(axis="y", visible=False)
        legend_elements = [
            mpatches.Patch(color="#E84855", label="Critical (>0.70)"),
            mpatches.Patch(color="#F4A261", label="High (0.40-0.70)"),
            mpatches.Patch(color="#2A9D8F", label="Medium (<0.40)"),
        ]
        ax.legend(handles=legend_elements, fontsize=9, loc="lower right")
        plt.tight_layout()
        png_path = out_dir / "fig8_sector_treemap.png"
        fig.savefig(png_path, dpi=DPI, bbox_inches="tight", facecolor=PALETTE["bg"])
        plt.close(fig)
        logger.info("Saved fallback fig8: %s", png_path)
        return png_path

    df = opportunity.copy()
    color_map = {"Critical": "#E84855", "High": "#F4A261", "Medium": "#2A9D8F"}
    fig = px.treemap(
        df, path=["priority", "sector"], values="opportunity_score",
        color="priority", color_discrete_map=color_map,
        custom_data=["avg_wage", "skill_deficit", "vacancy_idx", "youth_share"],
        title="<b>Sector Opportunity Score Treemap</b>  |  India Youth Employment Prioritisation",
    )
    fig.update_traces(
        hovertemplate=(
            "<b>%{label}</b><br>Opportunity Score: %{value:.4f}<br>"
            "Avg Real Wage Index: %{customdata[0]:.1f}<br>"
            "Skill Deficit: %{customdata[1]:.3f}<br>"
            "Vacancy Index: %{customdata[2]:.1f}<br>"
            "Youth Share: %{customdata[3]:.1f}%<extra></extra>"
        ),
        textinfo="label+value", textfont_size=13,
    )
    fig.update_layout(
        margin=dict(t=60, l=10, r=10, b=10),
        font=dict(family="Arial", size=12),
        title_font_size=15, title_x=0.02, paper_bgcolor="#F8F9FA",
    )
    html_path = out_dir / "fig8_sector_treemap.html"
    fig.write_html(str(html_path))
    logger.info("Saved interactive treemap: %s", html_path)
    return html_path


def generate_all_figures(results: dict, out_dir: Path) -> list:
    """Generate all 8 figures and return list of output paths."""
    out_dir = Path(out_dir)
    paths = []
    logger.info("Generating all figures ...")
    paths.append(fig1_national_trend(results["national_trend"], out_dir))
    paths.append(fig2_state_heatmap(results["regional_heatmap"], out_dir))
    paths.append(fig3_gender_gap(results["gender_gap"], out_dir))
    paths.append(fig4_urban_rural(results["urban_rural"], out_dir))
    paths.append(fig5_sector_skill_deficit(results["sector_analysis"], out_dir))
    paths.append(fig6_correlation_heatmap(results["correlation"], out_dir))
    paths.append(fig7_forecast(results["forecast"], out_dir))
    paths.append(fig8_plotly_treemap(results["opportunity_score"], out_dir))
    logger.info("All %d figures generated.", len(paths))
    return paths
