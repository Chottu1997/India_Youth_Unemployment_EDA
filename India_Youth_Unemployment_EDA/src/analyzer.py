"""
analyzer.py
-----------
Core analysis engine. Runs all statistical analyses on processed data:
  - National & state-level unemployment trends
  - Gender gap and urban-rural disparity
  - Sector-wise skill deficit ranking
  - Correlation matrix (macro indicators vs unemployment)
  - High-risk state identification
  - Linear regression forecast to 2028 (Scikit-learn)
  - Sector opportunity scoring
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

FORECAST_YEARS = list(range(2025, 2029))
RANDOM_SEED = 42


class Analyzer:
    """Runs all analyses and returns result dicts ready for visualisation."""

    def __init__(self):
        self.results: dict = {}

    def run_all(self, datasets: dict) -> dict:
        master = datasets["master"]
        cmie   = datasets["cmie"]
        plfs   = datasets["plfs"]

        self.results = {
            "national_trend":    self.national_trend(master),
            "state_trend":       self.state_trend(master),
            "gender_gap":        self.gender_gap_analysis(plfs),
            "urban_rural":       self.urban_rural_analysis(plfs),
            "sector_analysis":   self.sector_analysis(cmie),
            "correlation":       self.correlation_analysis(master),
            "high_risk_states":  self.high_risk_states(master),
            "forecast":          self.forecast_national(master),
            "sector_forecast":   self.forecast_sectors(cmie),
            "opportunity_score": self.opportunity_score(cmie, master),
            "regional_heatmap":  self.regional_heatmap_data(master),
        }
        logger.info("Analysis complete. %d result sets computed.", len(self.results))
        return self.results

    def national_trend(self, master: pd.DataFrame) -> pd.DataFrame:
        cols = ["youth_unemployment_rate", "total_unemployment_rate",
                "gender_gap", "urban_rural_disparity", "youth_vulnerability_idx",
                "youth_crisis_score", "gdp_growth_pct", "skill_index"]
        available = [c for c in cols if c in master.columns]
        trend = master.groupby("year")[available].mean().round(3).reset_index()
        logger.info("National trend: %d years", len(trend))
        return trend

    def state_trend(self, master: pd.DataFrame) -> pd.DataFrame:
        state_avg = (
            master.groupby(["state", "region"])["youth_unemployment_rate"]
            .agg(["mean", "min", "max", "std"])
            .round(2)
            .reset_index()
            .rename(columns={"mean": "avg_rate", "min": "min_rate",
                              "max": "max_rate", "std": "std_rate"})
            .sort_values("avg_rate", ascending=False)
        )
        return state_avg

    def gender_gap_analysis(self, plfs: pd.DataFrame) -> pd.DataFrame:
        gen = (
            plfs[plfs["gender"].isin(["Male", "Female"])]
            .groupby(["year", "gender"])["unemployment_rate"]
            .mean().unstack("gender").reset_index()
        )
        gen.columns.name = None
        if "Male" in gen.columns and "Female" in gen.columns:
            gen["gap"] = (gen["Male"] - gen["Female"]).round(2)
        gen = gen.rename(columns={"Male": "male_rate", "Female": "female_rate"})
        return gen

    def urban_rural_analysis(self, plfs: pd.DataFrame) -> pd.DataFrame:
        ur = (
            plfs[plfs["residence"].isin(["Urban", "Rural"])]
            .groupby(["year", "residence"])["unemployment_rate"]
            .mean().unstack("residence").reset_index()
        )
        ur.columns.name = None
        if "Urban" in ur.columns and "Rural" in ur.columns:
            ur["disparity"] = (ur["Urban"] - ur["Rural"]).round(2)
        return ur

    def sector_analysis(self, cmie: pd.DataFrame) -> pd.DataFrame:
        sec = (
            cmie.groupby("sector").agg(
                avg_employment=("employment_millions", "mean"),
                total_employment=("employment_millions", "sum"),
                avg_youth_share=("youth_share_pct", "mean"),
                avg_vacancy_idx=("vacancy_index", "mean"),
                avg_skill_demand=("skill_demand_score", "mean"),
                avg_skill_deficit=("skill_deficit_score", "mean"),
                avg_real_wage=("real_wage_index", "mean"),
                avg_growth_rate=("sector_growth_rate", "mean"),
            )
            .round(3)
            .reset_index()
            .sort_values("avg_skill_deficit", ascending=False)
        )
        sec["opportunity_rank"] = range(1, len(sec) + 1)
        return sec

    def correlation_analysis(self, master: pd.DataFrame) -> pd.DataFrame:
        corr_cols = [
            "youth_unemployment_rate", "gdp_growth_pct", "literacy_rate",
            "skill_index", "higher_education_enrolment", "internet_penetration",
            "gender_gap", "urban_rural_disparity", "labour_slack_index",
        ]
        available = [c for c in corr_cols if c in master.columns]
        corr_matrix = master[available].corr().round(3)
        return corr_matrix

    def high_risk_states(self, master: pd.DataFrame) -> pd.DataFrame:
        risk = (
            master.groupby("state").agg(
                avg_rate=("youth_unemployment_rate", "mean"),
                high_risk_years=("high_risk_flag", "sum"),
                max_rate=("youth_unemployment_rate", "max"),
                avg_crisis_score=("youth_crisis_score", "mean"),
                region=("region", "first"),
            )
            .round(3)
            .reset_index()
            .sort_values("avg_rate", ascending=False)
            .head(15)
        )
        return risk

    def forecast_national(self, master: pd.DataFrame) -> dict:
        logger.info("Running national unemployment forecast ...")
        feature_cols = ["year", "gdp_growth_pct", "skill_index", "internet_penetration"]
        available = [c for c in feature_cols if c in master.columns]

        non_year = [c for c in available if c != "year"]
        agg = master.groupby("year")[["youth_unemployment_rate"] + non_year].mean().reset_index()
        available = ["year"] + non_year
        agg = agg.dropna()

        X = agg[available].values
        y = agg["youth_unemployment_rate"].values

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = LinearRegression()
        model.fit(X_scaled, y)

        y_pred_train = model.predict(X_scaled)
        r2   = r2_score(y, y_pred_train)
        mae  = mean_absolute_error(y, y_pred_train)
        rmse = np.sqrt(mean_squared_error(y, y_pred_train))
        logger.info("  Forecast R2=%.3f  MAE=%.3f  RMSE=%.3f", r2, mae, rmse)

        last = agg.iloc[-1]
        future_rows = []
        for yr in FORECAST_YEARS:
            steps = yr - int(last["year"])
            row = {
                "year": yr,
                "gdp_growth_pct": last.get("gdp_growth_pct", 6.5) + steps * 0.1,
                "skill_index": min(100, last.get("skill_index", 55) + steps * 1.2),
                "internet_penetration": min(100, last.get("internet_penetration", 65) + steps * 2.0),
            }
            future_rows.append({k: row.get(k, 0) for k in available})

        X_future = scaler.transform(pd.DataFrame(future_rows)[available].values)
        y_future = model.predict(X_future).clip(0, 80)

        historical = pd.DataFrame({"year": agg["year"].values, "rate": y, "type": "Historical"})
        forecast_df = pd.DataFrame({
            "year": FORECAST_YEARS, "rate": y_future.round(2), "type": "Forecast"
        })
        combined = pd.concat([historical, forecast_df], ignore_index=True)

        return {
            "combined": combined,
            "metrics": {"r2": round(r2, 4), "mae": round(mae, 4), "rmse": round(rmse, 4)},
            "model": model,
            "coefficients": dict(zip(available, model.coef_.round(4))),
        }

    def forecast_sectors(self, cmie: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for sector, grp in cmie.groupby("sector"):
            grp = grp.sort_values("year").dropna(subset=["employment_millions"])
            if len(grp) < 4:
                continue
            X = grp[["year"]].values
            y = grp["employment_millions"].values
            model = LinearRegression()
            model.fit(X, y)
            for yr in FORECAST_YEARS:
                pred = max(0, model.predict([[yr]])[0])
                rows.append({"sector": sector, "year": yr,
                             "employment_millions": round(pred, 3), "type": "Forecast"})

        forecast_df = pd.DataFrame(rows)
        historical = cmie[["sector", "year", "employment_millions"]].copy()
        historical["type"] = "Historical"
        return pd.concat([historical, forecast_df], ignore_index=True)

    def opportunity_score(self, cmie: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
        sec = cmie.groupby("sector").agg(
            skill_deficit=("skill_deficit_score", "mean"),
            vacancy_idx=("vacancy_index", "mean"),
            youth_share=("youth_share_pct", "mean"),
            growth_rate=("sector_growth_rate", "mean"),
            avg_wage=("real_wage_index", "mean"),
        ).reset_index()

        def _norm(series):
            rng = series.max() - series.min()
            return (series - series.min()) / rng if rng != 0 else series * 0

        sec["opportunity_score"] = (
            0.40 * _norm(sec["skill_deficit"]) +
            0.30 * _norm(sec["vacancy_idx"]) +
            0.20 * _norm(sec["youth_share"]) +
            0.10 * _norm(sec["growth_rate"].fillna(0))
        ).round(4)

        sec = sec.sort_values("opportunity_score", ascending=False).reset_index(drop=True)
        sec["priority"] = ["Critical" if s > 0.7 else "High" if s > 0.4 else "Medium"
                           for s in sec["opportunity_score"]]
        return sec

    def regional_heatmap_data(self, master: pd.DataFrame) -> pd.DataFrame:
        pivot = master.pivot_table(
            index="state", columns="year",
            values="youth_unemployment_rate", aggfunc="mean"
        ).round(2)
        return pivot


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from data_loader import DataLoader
    from preprocessor import Preprocessor

    raw = DataLoader().load_all()
    processed = Preprocessor().run(raw)
    results = Analyzer().run_all(processed)

    print("\n=== National Trend ===")
    print(results["national_trend"].to_string(index=False))
    print("\n=== Top Opportunity Sectors ===")
    print(results["opportunity_score"][["sector", "opportunity_score", "priority"]].to_string(index=False))
    print("\n=== Forecast Metrics ===")
    print(results["forecast"]["metrics"])
