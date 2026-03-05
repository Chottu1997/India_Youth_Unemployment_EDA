"""
test_all.py
-----------
16 pytest unit tests covering:
  - DataLoader schema validation
  - Preprocessor cleaning & feature engineering
  - Analyzer outputs correctness
  - Forecast model metrics
  - Edge cases (empty data, null columns)

Run:
    pytest tests/test_all.py -v
    pytest tests/test_all.py -v --tb=short
"""

import sys
import pytest
import pandas as pd
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data_loader  import DataLoader, EXPECTED_SCHEMAS
from preprocessor import Preprocessor, CPI_INDEX
from analyzer     import Analyzer


# ---------------------------------------------------------------------------
#  Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def ilo_df():
    return pd.DataFrame({
        "state": ["Bihar", "Kerala", "Karnataka"] * 4,
        "year":  [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026],
        "youth_unemployment_rate": [38.0, 17.0, 19.0, 39.0, 18.0, 20.0,
                                     42.0, 22.0, 21.0, 35.0, 20.0, 19.5],
        "total_unemployment_rate": [22.0, 9.0, 11.0, 23.0, 10.0, 12.0,
                                     25.0, 12.0, 12.0, 20.0, 11.0, 11.0],
        "youth_labour_force":       [2000000] * 12,
        "region": ["East", "South", "South"] * 4,
    })


@pytest.fixture
def cmie_df():
    rows = []
    sectors = ["It & Technology", "Agriculture & Allied", "Energy & Renewables",
               "Manufacturing", "Healthcare & Pharma"]
    for s in sectors:
        for yr in range(2015, 2027):
            rows.append({
                "sector": s, "year": yr,
                "employment_millions": np.random.uniform(5, 80),
                "youth_share_pct": np.random.uniform(20, 55),
                "vacancy_index": np.random.uniform(20, 90),
                "avg_wage_inr": np.random.uniform(10000, 60000),
                "skill_demand_score": np.random.uniform(20, 85),
            })
    return pd.DataFrame(rows)


@pytest.fixture
def plfs_df():
    rows = []
    for state in ["Bihar", "Kerala", "Karnataka"]:
        for yr in range(2015, 2027):
            for gender in ["Male", "Female"]:
                for res in ["Urban", "Rural"]:
                    rows.append({
                        "state": state, "year": yr,
                        "gender": gender, "residence": res,
                        "education_level": "Secondary",
                        "unemployment_rate": np.random.uniform(10, 45),
                        "labour_force_participation": np.random.uniform(30, 70),
                    })
    return pd.DataFrame(rows)


@pytest.fixture
def worldbank_df():
    rows = []
    for state in ["Bihar", "Kerala", "Karnataka"]:
        for yr in range(2015, 2027):
            rows.append({
                "state": state, "year": yr,
                "gdp_growth_pct": np.random.uniform(2, 10),
                "literacy_rate": np.random.uniform(60, 95),
                "higher_education_enrolment": np.random.uniform(15, 50),
                "skill_index": np.random.uniform(25, 80),
                "internet_penetration": np.random.uniform(20, 85),
            })
    return pd.DataFrame(rows)


@pytest.fixture
def all_raw(ilo_df, cmie_df, plfs_df, worldbank_df):
    return {"ilo": ilo_df, "cmie": cmie_df, "plfs": plfs_df, "worldbank": worldbank_df}


@pytest.fixture
def processed(all_raw):
    return Preprocessor().run(all_raw)


# ---------------------------------------------------------------------------
#  Test Group 1: DataLoader
# ---------------------------------------------------------------------------

class TestDataLoader:

    def test_schema_keys_defined(self):
        """EXPECTED_SCHEMAS must contain all four dataset keys."""
        assert set(EXPECTED_SCHEMAS.keys()) == {"ilo", "cmie", "plfs", "worldbank"}

    def test_schema_ilo_columns(self):
        """ILO schema must include core required columns."""
        required = {"state", "year", "youth_unemployment_rate"}
        assert required.issubset(set(EXPECTED_SCHEMAS["ilo"]))

    def test_schema_cmie_columns(self):
        """CMIE schema must include sector, vacancy_index, skill_demand_score."""
        required = {"sector", "vacancy_index", "skill_demand_score"}
        assert required.issubset(set(EXPECTED_SCHEMAS["cmie"]))

    def test_file_not_found_raises(self, tmp_path):
        """Loading a missing file must raise FileNotFoundError."""
        loader = DataLoader(raw_dir=tmp_path)
        with pytest.raises(FileNotFoundError, match="Dataset not found"):
            loader.load_ilo()

    def test_schema_validation_raises_on_missing_col(self, tmp_path):
        """Validator should raise ValueError when a required column is absent."""
        bad_csv = tmp_path / "ilo_youth_unemployment.csv"
        pd.DataFrame({"state": ["X"], "year": [2020]}).to_csv(bad_csv, index=False)
        loader = DataLoader(raw_dir=tmp_path)
        with pytest.raises(ValueError, match="Schema mismatch"):
            loader.load_ilo()


# ---------------------------------------------------------------------------
#  Test Group 2: Preprocessor Cleaning
# ---------------------------------------------------------------------------

class TestPreprocessorCleaning:

    def test_duplicate_rows_removed(self, all_raw):
        """Preprocessor must remove injected duplicates."""
        ilo_with_dups = pd.concat([all_raw["ilo"], all_raw["ilo"].head(3)], ignore_index=True)
        raw = {**all_raw, "ilo": ilo_with_dups}
        result = Preprocessor().run(raw)
        original_pairs = set(zip(all_raw["ilo"]["state"], all_raw["ilo"]["year"]))
        cleaned_pairs  = set(zip(result["ilo"]["state"], result["ilo"]["year"]))
        assert cleaned_pairs == original_pairs

    def test_null_imputation_leaves_no_nans(self, all_raw):
        """After preprocessing, core numeric columns must have zero NaNs."""
        ilo_nulls = all_raw["ilo"].copy()
        ilo_nulls.loc[0:3, "youth_unemployment_rate"] = np.nan
        raw = {**all_raw, "ilo": ilo_nulls}
        result = Preprocessor().run(raw)
        assert result["ilo"]["youth_unemployment_rate"].isna().sum() == 0

    def test_unemployment_rate_clipped_to_valid_range(self, all_raw):
        """Youth unemployment rate must stay within 0-80 after cleaning."""
        ilo_extreme = all_raw["ilo"].copy()
        ilo_extreme["youth_unemployment_rate"] = 150.0
        raw = {**all_raw, "ilo": ilo_extreme}
        result = Preprocessor().run(raw)
        assert result["ilo"]["youth_unemployment_rate"].max() <= 80

    def test_state_names_title_cased(self, all_raw):
        """State names must be title-cased after cleaning."""
        ilo_messy = all_raw["ilo"].copy()
        ilo_messy["state"] = ilo_messy["state"].str.upper()
        raw = {**all_raw, "ilo": ilo_messy}
        result = Preprocessor().run(raw)
        for s in result["ilo"]["state"]:
            assert s == s.title(), f"State not title-cased: {s}"

    def test_cpi_index_has_all_years(self):
        """CPI_INDEX must contain a value for every year in the dataset."""
        for yr in range(2015, 2027):
            assert yr in CPI_INDEX, f"Missing CPI for year {yr}"


# ---------------------------------------------------------------------------
#  Test Group 3: Feature Engineering
# ---------------------------------------------------------------------------

class TestFeatureEngineering:

    def test_gender_gap_column_created(self, processed):
        """master DataFrame must contain 'gender_gap' column."""
        assert "gender_gap" in processed["master"].columns

    def test_urban_rural_disparity_column_created(self, processed):
        """master DataFrame must contain 'urban_rural_disparity' column."""
        assert "urban_rural_disparity" in processed["master"].columns

    def test_skill_deficit_score_in_cmie(self, processed):
        """CMIE processed DataFrame must have 'skill_deficit_score'."""
        assert "skill_deficit_score" in processed["cmie"].columns

    def test_sector_growth_rate_in_cmie(self, processed):
        """CMIE processed DataFrame must have 'sector_growth_rate'."""
        assert "sector_growth_rate" in processed["cmie"].columns

    def test_youth_crisis_score_bounded(self, processed):
        """youth_crisis_score must be within [0, 1]."""
        scores = processed["master"]["youth_crisis_score"].dropna()
        assert scores.min() >= 0.0, "crisis score below 0"
        assert scores.max() <= 1.0 + 1e-6, f"crisis score above 1: {scores.max()}"

    def test_high_risk_flag_is_binary(self, processed):
        """high_risk_flag must only contain 0 or 1."""
        unique_vals = set(processed["master"]["high_risk_flag"].unique())
        assert unique_vals.issubset({0, 1}), f"Non-binary values: {unique_vals}"

    def test_real_wage_index_positive(self, processed):
        """real_wage_index must be strictly positive."""
        assert (processed["cmie"]["real_wage_index"] > 0).all()


# ---------------------------------------------------------------------------
#  Test Group 4: Analyzer
# ---------------------------------------------------------------------------

class TestAnalyzer:

    @pytest.fixture
    def results(self, processed):
        return Analyzer().run_all(processed)

    def test_national_trend_has_all_years(self, results):
        """national_trend must include all 12 years (2015-2026)."""
        years = set(results["national_trend"]["year"])
        assert set(range(2015, 2027)) == years

    def test_sector_analysis_has_all_sectors(self, results, cmie_df):
        """sector_analysis must cover every sector present in CMIE data."""
        expected_sectors = set(cmie_df["sector"].str.title().unique())
        result_sectors   = set(results["sector_analysis"]["sector"].unique())
        assert expected_sectors == result_sectors

    def test_forecast_metrics_present(self, results):
        """forecast result must contain r2, mae, rmse keys."""
        metrics = results["forecast"]["metrics"]
        assert "r2"   in metrics
        assert "mae"  in metrics
        assert "rmse" in metrics

    def test_forecast_r2_reasonable(self, results):
        """Model R2 must be > 0 (better than a flat mean baseline)."""
        assert results["forecast"]["metrics"]["r2"] > 0

    def test_opportunity_score_bounded(self, results):
        """opportunity_score values must be in [0, 1]."""
        scores = results["opportunity_score"]["opportunity_score"]
        assert scores.min() >= 0
        assert scores.max() <= 1 + 1e-6

    def test_high_risk_states_sorted_descending(self, results):
        """high_risk_states must be sorted by avg_rate descending."""
        rates = results["high_risk_states"]["avg_rate"].tolist()
        assert rates == sorted(rates, reverse=True)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
