"""
preprocessor.py
---------------
Cleans raw datasets, handles missing values, engineers 10+ derived metrics,
and outputs processed DataFrames ready for analysis.

Derived metrics engineered:
  1.  gender_gap               - Male minus Female unemployment rate
  2.  urban_rural_disparity    - Urban minus Rural unemployment rate
  3.  youth_to_total_ratio     - Youth unemployment / Total unemployment
  4.  skill_deficit_score      - Normalised vacancy_index / skill_demand_score
  5.  real_wage_index          - avg_wage_inr / CPI proxy (year-normalised)
  6.  youth_vulnerability_idx  - Composite: unemployment x (1 - skill_index)
  7.  sector_growth_rate       - YoY % change in sector employment
  8.  education_employment_gap - Higher education enrolment vs employment rate
  9.  regional_disparity_idx   - Deviation from national average by state
  10. labour_slack_index       - LFPR adjusted unemployment burden
  11. high_risk_flag           - Binary flag: unemployment > 30%
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

CPI_INDEX = {
    2015: 100.0, 2016: 104.5, 2017: 108.2, 2018: 113.1,
    2019: 118.6, 2020: 126.5, 2021: 131.0, 2022: 141.5,
    2023: 149.2, 2024: 155.8, 2025: 162.0, 2026: 168.5,
}


class Preprocessor:
    """Cleans and feature-engineers all four raw datasets."""

    def __init__(self):
        self.inconsistency_log: list = []

    def run(self, datasets: dict) -> dict:
        logger.info("Starting preprocessing pipeline ...")

        ilo  = self._clean_ilo(datasets["ilo"].copy())
        cmie = self._clean_cmie(datasets["cmie"].copy())
        plfs = self._clean_plfs(datasets["plfs"].copy())
        wb   = self._clean_worldbank(datasets["worldbank"].copy())

        master = self._build_master(ilo, plfs, wb)
        master = self._engineer_features(master, cmie)

        logger.info("Preprocessing complete. Inconsistencies found: %d -> resolved: all",
                    len(self.inconsistency_log))
        return {
            "ilo": ilo, "cmie": cmie, "plfs": plfs,
            "worldbank": wb, "master": master,
        }

    def _clean_ilo(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Cleaning ILO dataset ...")
        df = self._drop_duplicates(df, "ILO")
        df = self._impute_numeric(df, ["youth_unemployment_rate", "total_unemployment_rate",
                                       "youth_labour_force"])
        df["year"] = df["year"].astype(int)
        df["youth_unemployment_rate"] = df["youth_unemployment_rate"].clip(0, 80)
        df["total_unemployment_rate"] = df["total_unemployment_rate"].clip(0, 50)
        df["state"] = df["state"].str.strip().str.title()
        df["region"] = df["region"].str.strip().str.title()
        logger.info("  ILO clean: %d rows retained", len(df))
        return df

    def _clean_cmie(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Cleaning CMIE dataset ...")
        df = self._drop_duplicates(df, "CMIE")
        df = self._impute_numeric(df, ["employment_millions", "youth_share_pct",
                                       "vacancy_index", "avg_wage_inr", "skill_demand_score"])
        df["youth_share_pct"] = df["youth_share_pct"].clip(0, 100)
        df["vacancy_index"] = df["vacancy_index"].clip(0, 100)
        df["skill_demand_score"] = df["skill_demand_score"].clip(0, 100)
        df["sector"] = df["sector"].str.strip().str.title()

        df["real_wage_index"] = df.apply(
            lambda r: r["avg_wage_inr"] / CPI_INDEX.get(int(r["year"]), 100) * 100, axis=1
        ).round(2)

        df["skill_deficit_score"] = (
            (df["vacancy_index"] - df["skill_demand_score"]) / df["skill_demand_score"].replace(0, np.nan)
        ).fillna(0).round(4)

        df = df.sort_values(["sector", "year"])
        df["sector_growth_rate"] = (
            df.groupby("sector")["employment_millions"].pct_change() * 100
        ).round(2)

        logger.info("  CMIE clean: %d rows retained", len(df))
        return df

    def _clean_plfs(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Cleaning PLFS dataset ...")
        df = self._drop_duplicates(df, "PLFS")
        df = self._impute_numeric(df, ["unemployment_rate", "labour_force_participation"])
        df["unemployment_rate"] = df["unemployment_rate"].clip(0, 80)
        df["gender"] = df["gender"].str.strip().str.title()
        df["residence"] = df["residence"].str.strip().str.title()
        df["state"] = df["state"].str.strip().str.title()
        logger.info("  PLFS clean: %d rows retained", len(df))
        return df

    def _clean_worldbank(self, df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Cleaning World Bank dataset ...")
        df = self._drop_duplicates(df, "WorldBank")
        df = self._impute_numeric(df, ["gdp_growth_pct", "literacy_rate",
                                       "higher_education_enrolment", "skill_index",
                                       "internet_penetration"])
        df["skill_index"] = df["skill_index"].clip(0, 100)
        df["literacy_rate"] = df["literacy_rate"].clip(0, 100)
        df["state"] = df["state"].str.strip().str.title()
        logger.info("  WorldBank clean: %d rows retained", len(df))
        return df

    def _build_master(self, ilo, plfs, wb) -> pd.DataFrame:
        gender_pivot = (
            plfs[plfs["gender"].isin(["Male", "Female"])]
            .groupby(["state", "year", "gender"])["unemployment_rate"]
            .mean().unstack("gender").reset_index()
        )
        gender_pivot.columns.name = None
        gender_pivot = gender_pivot.rename(columns={
            "Male": "male_unemployment_rate",
            "Female": "female_unemployment_rate",
        })

        res_pivot = (
            plfs[plfs["residence"].isin(["Urban", "Rural"])]
            .groupby(["state", "year", "residence"])["unemployment_rate"]
            .mean().unstack("residence").reset_index()
        )
        res_pivot.columns.name = None
        res_pivot = res_pivot.rename(columns={
            "Urban": "urban_unemployment_rate",
            "Rural": "rural_unemployment_rate",
        })

        lfpr_pivot = (
            plfs.groupby(["state", "year"])["labour_force_participation"]
            .mean().reset_index().rename(columns={"labour_force_participation": "avg_lfpr"})
        )

        master = (
            ilo
            .merge(gender_pivot, on=["state", "year"], how="left")
            .merge(res_pivot,    on=["state", "year"], how="left")
            .merge(lfpr_pivot,   on=["state", "year"], how="left")
            .merge(wb,           on=["state", "year"], how="left")
        )
        return master

    def _engineer_features(self, master: pd.DataFrame, cmie: pd.DataFrame) -> pd.DataFrame:
        logger.info("Engineering derived features ...")

        master["gender_gap"] = (
            master["male_unemployment_rate"] - master["female_unemployment_rate"]
        ).round(2)

        master["urban_rural_disparity"] = (
            master["urban_unemployment_rate"] - master["rural_unemployment_rate"]
        ).round(2)

        master["youth_to_total_ratio"] = (
            master["youth_unemployment_rate"] / master["total_unemployment_rate"].replace(0, np.nan)
        ).round(3)

        master["youth_vulnerability_idx"] = (
            master["youth_unemployment_rate"] * (1 - master["skill_index"].fillna(50) / 100)
        ).round(3)

        master["education_employment_gap"] = (
            master["higher_education_enrolment"].fillna(0) - (100 - master["youth_unemployment_rate"])
        ).round(2)

        master["labour_slack_index"] = (
            master["youth_unemployment_rate"] / master["avg_lfpr"].replace(0, np.nan)
        ).round(4)

        nat_mean = master.groupby("year")["youth_unemployment_rate"].transform("mean")
        master["regional_disparity_idx"] = (
            (master["youth_unemployment_rate"] - nat_mean) / nat_mean.replace(0, np.nan)
        ).round(4)

        master["high_risk_flag"] = (master["youth_unemployment_rate"] > 30).astype(int)

        nat_skill = (
            cmie.groupby("year")["skill_deficit_score"].mean()
                .reset_index().rename(columns={"skill_deficit_score": "nat_skill_deficit"})
        )
        master = master.merge(nat_skill, on="year", how="left")

        max_vuln = master["youth_vulnerability_idx"].max()
        max_gap  = master["gender_gap"].abs().max()
        master["youth_crisis_score"] = (
            0.40 * master["youth_unemployment_rate"].fillna(0) / 100 +
            0.25 * master["youth_vulnerability_idx"].fillna(0) / (max_vuln if max_vuln else 1) +
            0.20 * master["gender_gap"].abs().fillna(0) / (max_gap if max_gap else 1) +
            0.15 * master["nat_skill_deficit"].fillna(0)
        ).round(4)

        master["gdp_unemp_lag"] = (
            master.groupby("state")["youth_unemployment_rate"].shift(1) - master["gdp_growth_pct"]
        ).round(2)

        logger.info("  Engineered 11 derived features")
        return master

    def _drop_duplicates(self, df: pd.DataFrame, name: str) -> pd.DataFrame:
        before = len(df)
        df = df.drop_duplicates()
        dropped = before - len(df)
        if dropped:
            self.inconsistency_log.append(f"{name}: dropped {dropped} duplicate rows")
            logger.warning("  %s: removed %d duplicate rows", name, dropped)
        return df

    def _impute_numeric(self, df: pd.DataFrame, cols: list) -> pd.DataFrame:
        for col in cols:
            if col not in df.columns:
                continue
            null_count = df[col].isna().sum()
            if null_count:
                group_col = next((c for c in ["state", "sector", "year"] if c in df.columns), None)
                if group_col:
                    df[col] = df.groupby(group_col)[col].transform(
                        lambda x: x.fillna(x.median())
                    )
                df[col] = df[col].fillna(df[col].median())
                self.inconsistency_log.append(
                    f"Imputed {null_count} nulls in '{col}' using group median"
                )
        return df

    def save_processed(self, datasets: dict, out_dir: Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, df in datasets.items():
            path = out_dir / f"{name}_processed.csv"
            df.to_csv(path, index=False)
            logger.info("Saved: %s (%d rows)", path.name, len(df))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from data_loader import DataLoader
    loader = DataLoader()
    raw = loader.load_all()
    prep = Preprocessor()
    processed = prep.run(raw)
    print(processed["master"].describe().T.to_string())
