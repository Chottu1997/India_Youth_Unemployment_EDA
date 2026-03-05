"""
main.py
-------
Orchestrates the full India Youth Unemployment EDA pipeline:
  1. Generate raw datasets (if missing)
  2. Load all 4 datasets
  3. Preprocess + engineer features
  4. Run all analyses
  5. Generate all 8 visualisations
  6. Save processed data
  7. Print executive summary

Usage:
    python main.py
    python main.py --skip-generate   # if data/raw already exists
    python main.py --figures-only    # skip analysis, just re-render figures
    python main.py --no-figures      # skip figure generation
"""

import sys
import argparse
import logging
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from data_loader  import DataLoader
from preprocessor import Preprocessor
from analyzer     import Analyzer
from visualizer   import generate_all_figures

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(name)s  |  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")

PROCESSED_DIR = Path("data/processed")
FIGURES_DIR   = Path("outputs/figures")
RAW_DIR       = Path("data/raw")


def parse_args():
    p = argparse.ArgumentParser(description="India Youth Unemployment EDA Pipeline")
    p.add_argument("--skip-generate", action="store_true",
                   help="Skip dataset generation (use existing raw CSVs)")
    p.add_argument("--figures-only",  action="store_true",
                   help="Only regenerate figures from processed data")
    p.add_argument("--no-figures",    action="store_true",
                   help="Skip figure generation (analysis only)")
    return p.parse_args()


def ensure_datasets():
    expected = [
        "ilo_youth_unemployment.csv",
        "cmie_industry_employment.csv",
        "plfs_demographics.csv",
        "worldbank_indicators.csv",
    ]
    missing = [f for f in expected if not (RAW_DIR / f).exists()]
    if missing:
        logger.info("Raw datasets not found. Generating now ...")
        import generate_datasets  # noqa
    else:
        logger.info("Raw datasets already present. Skipping generation.")


def print_executive_summary(results: dict) -> None:
    trend     = results["national_trend"]
    latest_yr = trend["year"].max()
    earliest  = trend.loc[trend["year"] == trend["year"].min(), "youth_unemployment_rate"].values[0]
    latest    = trend.loc[trend["year"] == latest_yr, "youth_unemployment_rate"].values[0]
    peak      = trend["youth_unemployment_rate"].max()
    peak_yr   = trend.loc[trend["youth_unemployment_rate"].idxmax(), "year"]

    opp      = results["opportunity_score"]
    critical = opp[opp["priority"] == "Critical"]["sector"].tolist()

    forecast  = results["forecast"]
    fc_df     = forecast["combined"]
    rate_2028 = fc_df.loc[fc_df["year"] == 2028, "rate"].values
    rate_2028 = rate_2028[0] if len(rate_2028) else "N/A"
    r2        = forecast["metrics"]["r2"]

    high_risk = results["high_risk_states"]

    sep = "-" * 65
    print(f"\n{sep}")
    print("  INDIA YOUTH UNEMPLOYMENT EDA -- EXECUTIVE SUMMARY")
    print(sep)
    print(f"  Analysis period : 2015-2026  |  30 states  |  12 sectors")
    print(f"  Datasets used   : ILO, CMIE, PLFS, World Bank")
    print(sep)
    print(f"  UNEMPLOYMENT TREND")
    print(f"     2015 baseline     : {earliest:.1f}%")
    print(f"     Peak rate         : {peak:.1f}%  (Year: {peak_yr})")
    print(f"     Latest ({latest_yr})     : {latest:.1f}%")
    print(f"     Change 2015-{latest_yr}  : {latest - earliest:+.1f}pp")
    print(sep)
    print(f"  SECTOR INTELLIGENCE")
    print(f"     Critical sectors  : {', '.join(critical) if critical else 'None'}")
    top_sec = opp.iloc[0]
    print(f"     Top priority      : {top_sec['sector']}  "
          f"(score={top_sec['opportunity_score']:.4f})")
    print(sep)
    print(f"  FORECAST (Linear Regression)")
    print(f"     Model R2          : {r2:.4f}")
    if isinstance(rate_2028, float):
        print(f"     Projected 2028    : {rate_2028:.1f}%")
    print(sep)
    print(f"  HIGH-RISK STATES (Top 5)")
    for _, row in high_risk.head(5).iterrows():
        print(f"     {row['state']:<22}  avg={row['avg_rate']:.1f}%  "
              f"crisis_score={row['avg_crisis_score']:.4f}")
    print(sep)
    print(f"  Outputs saved to : {FIGURES_DIR.resolve()}")
    print(sep + "\n")


def main():
    args = parse_args()
    t0 = time.time()
    logger.info("=" * 60)
    logger.info("  India Youth Unemployment EDA Pipeline -- START")
    logger.info("=" * 60)

    if not args.skip_generate and not args.figures_only:
        ensure_datasets()

    logger.info("[1/4] Loading datasets ...")
    loader = DataLoader()
    raw = loader.load_all()

    logger.info("[2/4] Preprocessing & feature engineering ...")
    prep = Preprocessor()
    processed = prep.run(raw)

    if not args.figures_only:
        prep.save_processed(processed, PROCESSED_DIR)

    logger.info("[3/4] Running analyses ...")
    analyzer = Analyzer()
    results  = analyzer.run_all(processed)

    if not args.no_figures:
        logger.info("[4/4] Generating visualisations ...")
        paths = generate_all_figures(results, FIGURES_DIR)
        logger.info("Generated %d figures.", len(paths))

    elapsed = time.time() - t0
    print_executive_summary(results)
    logger.info("Pipeline complete in %.1f seconds.", elapsed)


if __name__ == "__main__":
    main()
