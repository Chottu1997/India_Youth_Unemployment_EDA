"""
data_loader.py
--------------
Handles loading of all 4 raw datasets from ILO, CMIE, PLFS, and World Bank.
Provides validation, schema checks, and unified access interface.
"""

import pandas as pd
import numpy as np
import os
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger(__name__)

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

EXPECTED_SCHEMAS = {
    "ilo": ["state", "year", "youth_unemployment_rate", "total_unemployment_rate",
            "youth_labour_force", "region"],
    "cmie": ["sector", "year", "employment_millions", "youth_share_pct",
             "vacancy_index", "avg_wage_inr", "skill_demand_score"],
    "plfs": ["state", "year", "gender", "residence", "unemployment_rate",
             "labour_force_participation", "education_level"],
    "worldbank": ["state", "year", "gdp_growth_pct", "literacy_rate",
                  "higher_education_enrolment", "skill_index", "internet_penetration"],
}


class DataLoader:
    """Loads and validates all raw datasets for the India Youth Unemployment project."""

    def __init__(self, raw_dir: Path = RAW_DIR):
        self.raw_dir = Path(raw_dir)
        self._cache: dict = {}

    def load_ilo(self) -> pd.DataFrame:
        return self._load("ilo_youth_unemployment.csv", "ilo")

    def load_cmie(self) -> pd.DataFrame:
        return self._load("cmie_industry_employment.csv", "cmie")

    def load_plfs(self) -> pd.DataFrame:
        return self._load("plfs_demographics.csv", "plfs")

    def load_worldbank(self) -> pd.DataFrame:
        return self._load("worldbank_indicators.csv", "worldbank")

    def load_all(self) -> dict:
        return {
            "ilo":       self.load_ilo(),
            "cmie":      self.load_cmie(),
            "plfs":      self.load_plfs(),
            "worldbank": self.load_worldbank(),
        }

    def _load(self, filename: str, key: str) -> pd.DataFrame:
        if key in self._cache:
            logger.info("Returning cached dataset: %s", key)
            return self._cache[key]

        filepath = self.raw_dir / filename
        if not filepath.exists():
            raise FileNotFoundError(
                f"Dataset not found: {filepath}\n"
                f"Run `python generate_datasets.py` first to create raw data."
            )

        logger.info("Loading %s from %s", key.upper(), filepath)
        df = pd.read_csv(filepath)
        df = self._standardise_columns(df)
        self._validate_schema(df, key)
        self._cache[key] = df
        logger.info("  -> %d rows x %d cols loaded", *df.shape)
        return df

    @staticmethod
    def _standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
        df.columns = (
            df.columns.str.strip()
                      .str.lower()
                      .str.replace(" ", "_")
                      .str.replace(r"[^a-z0-9_]", "", regex=True)
        )
        return df

    def _validate_schema(self, df: pd.DataFrame, key: str) -> None:
        expected = EXPECTED_SCHEMAS.get(key, [])
        missing = [c for c in expected if c not in df.columns]
        if missing:
            raise ValueError(
                f"Schema mismatch in '{key}' dataset. Missing columns: {missing}"
            )
        logger.info("  -> Schema validation passed (%d expected columns present)", len(expected))

    def describe_all(self) -> None:
        datasets = self.load_all()
        for name, df in datasets.items():
            print(f"\n{'='*60}")
            print(f"  {name.upper()} dataset  |  {df.shape[0]} rows x {df.shape[1]} cols")
            print("="*60)
            print(df.dtypes.to_string())
            print(df.head(3).to_string())


if __name__ == "__main__":
    loader = DataLoader()
    loader.describe_all()
