"""
generate_datasets.py
--------------------
Generates all 4 synthetic raw CSV datasets that mirror real-world
ILO, CMIE, PLFS, and World Bank data for India's youth unemployment.

Run this FIRST before any other script:
    python generate_datasets.py

Output:
    data/raw/ilo_youth_unemployment.csv
    data/raw/cmie_industry_employment.csv
    data/raw/plfs_demographics.csv
    data/raw/worldbank_indicators.csv
"""

import pandas as pd
import numpy as np
from pathlib import Path

np.random.seed(42)
OUT = Path("data/raw")
OUT.mkdir(parents=True, exist_ok=True)

YEARS = list(range(2015, 2027))

STATES = {
    "Uttar Pradesh":      (32.5, "North",   True),
    "Bihar":              (38.2, "North",   True),
    "Rajasthan":          (27.4, "North",   True),
    "Madhya Pradesh":     (24.1, "Central", True),
    "Jharkhand":          (35.6, "East",    True),
    "Odisha":             (28.9, "East",    True),
    "West Bengal":        (31.4, "East",    True),
    "Assam":              (33.7, "NE",      True),
    "Manipur":            (41.2, "NE",      True),
    "Meghalaya":          (36.8, "NE",      True),
    "Tripura":            (39.1, "NE",      True),
    "Nagaland":           (43.5, "NE",      True),
    "Andhra Pradesh":     (22.8, "South",   False),
    "Telangana":          (20.1, "South",   False),
    "Karnataka":          (18.4, "South",   False),
    "Tamil Nadu":         (16.7, "South",   False),
    "Kerala":             (21.3, "South",   False),
    "Maharashtra":        (19.5, "West",    False),
    "Gujarat":            (14.2, "West",    False),
    "Punjab":             (25.6, "North",   False),
    "Haryana":            (23.9, "North",   False),
    "Himachal Pradesh":   (17.8, "North",   False),
    "Uttarakhand":        (20.4, "North",   False),
    "Goa":                (12.1, "West",    False),
    "Delhi":              (24.3, "North",   False),
    "Chhattisgarh":       (29.7, "Central", True),
    "Jammu & Kashmir":    (37.4, "North",   True),
    "Arunachal Pradesh":  (34.2, "NE",      True),
    "Sikkim":             (15.6, "NE",      False),
    "Mizoram":            (30.5, "NE",      True),
}

SECTORS = [
    ("Agriculture & Allied",     120.0, 38.5, 22.0, 18.0, 8500),
    ("Manufacturing",             55.0, 28.4, 55.0, 62.0, 18000),
    ("Construction",              45.0, 34.1, 40.0, 35.0, 14000),
    ("Trade & Commerce",          50.0, 29.8, 48.0, 44.0, 16000),
    ("IT & Technology",           10.0, 55.2, 82.0, 78.0, 55000),
    ("Healthcare & Pharma",       12.0, 31.5, 72.0, 68.0, 32000),
    ("Education & Training",      15.0, 26.4, 58.0, 54.0, 22000),
    ("Finance & Banking",          8.0, 32.1, 68.0, 65.0, 42000),
    ("Energy & Renewables",        3.5, 42.6, 88.0, 58.0, 38000),
    ("Tourism & Hospitality",     14.0, 45.8, 52.0, 38.0, 13000),
    ("Transport & Logistics",     22.0, 30.7, 45.0, 40.0, 17000),
    ("Media & Creative Economy",   4.0, 48.5, 62.0, 55.0, 28000),
]


def gen_ilo():
    rows = []
    for state, (base, region, high_risk) in STATES.items():
        for yr in YEARS:
            t = (yr - 2015) / 11
            covid_bump = 8.0 if yr in (2020, 2021) else 3.0 if yr == 2022 else 0
            trend = -base * 0.12 * t
            noise = np.random.normal(0, 1.8)
            yur = max(5, min(70, base + trend + covid_bump + noise))
            tur = max(2, yur * np.random.uniform(0.45, 0.65))
            ylf = np.random.randint(800_000, 12_000_000)
            rows.append({
                "state": state, "year": yr,
                "youth_unemployment_rate": round(yur, 2),
                "total_unemployment_rate": round(tur, 2),
                "youth_labour_force": ylf,
                "region": region,
            })
    df = pd.DataFrame(rows)
    idx_sample = np.random.choice(df.index, 40, replace=False)
    df.loc[idx_sample[:20], "youth_unemployment_rate"] = np.nan
    df.loc[idx_sample[20:], "total_unemployment_rate"] = np.nan
    df = pd.concat([df, df.sample(5)], ignore_index=True)
    df.to_csv(OUT / "ilo_youth_unemployment.csv", index=False)
    print(f"ILO dataset:        {len(df):>6} rows  -> data/raw/ilo_youth_unemployment.csv")


def gen_cmie():
    rows = []
    for sector_data in SECTORS:
        sector, base_emp, youth_sh, vac_idx, skill_dem, base_wage = sector_data
        for yr in YEARS:
            t = (yr - 2015) / 11
            covid_adj = -base_emp * 0.08 if yr == 2020 else \
                        -base_emp * 0.04 if yr == 2021 else \
                         base_emp * 0.03 if yr == 2022 else 0
            growth_noise = np.random.normal(0.02, 0.015)
            emp = max(0.5, base_emp * (1 + growth_noise * t) + covid_adj)
            vac  = max(0, min(100, vac_idx  + np.random.normal(0, 4) + t * 5))
            skd  = max(0, min(100, skill_dem + np.random.normal(0, 3) + t * 3))
            wage = base_wage * (1 + t * 0.45) * np.random.uniform(0.95, 1.05)
            rows.append({
                "sector": sector, "year": yr,
                "employment_millions": round(emp, 3),
                "youth_share_pct": round(youth_sh + np.random.normal(0, 1.5), 2),
                "vacancy_index": round(vac, 2),
                "avg_wage_inr": round(wage, 0),
                "skill_demand_score": round(skd, 2),
            })
    df = pd.DataFrame(rows)
    idx_sample = np.random.choice(df.index, 20, replace=False)
    df.loc[idx_sample, "vacancy_index"] = np.nan
    df = pd.concat([df, df.sample(3)], ignore_index=True)
    df.to_csv(OUT / "cmie_industry_employment.csv", index=False)
    print(f"CMIE dataset:       {len(df):>6} rows  -> data/raw/cmie_industry_employment.csv")


def gen_plfs():
    rows = []
    for state, (base, region, _) in STATES.items():
        for yr in YEARS:
            for gender, gender_mult in [("Male", 0.85), ("Female", 1.40)]:
                for residence, res_mult in [("Urban", 1.15), ("Rural", 0.88)]:
                    for edu in ["Below Secondary", "Secondary", "Graduate+"]:
                        edu_mult = {"Below Secondary": 1.3, "Secondary": 1.0, "Graduate+": 0.75}[edu]
                        t = (yr - 2015) / 11
                        covid_bump = 7 if yr == 2020 else 3 if yr == 2021 else 0
                        noise = np.random.normal(0, 1.5)
                        ur = max(2, min(75,
                                       base * gender_mult * res_mult * edu_mult
                                       - base * 0.1 * t + covid_bump + noise))
                        lfpr = max(10, min(85,
                                          (55 if gender == "Male" else 22) +
                                          (5 if residence == "Urban" else -3) +
                                          np.random.normal(0, 2) + t * 2))
                        rows.append({
                            "state": state, "year": yr,
                            "gender": gender, "residence": residence,
                            "education_level": edu,
                            "unemployment_rate": round(ur, 2),
                            "labour_force_participation": round(lfpr, 2),
                        })
    df = pd.DataFrame(rows)
    idx_sample = np.random.choice(df.index, 80, replace=False)
    df.loc[idx_sample, "unemployment_rate"] = np.nan
    df = pd.concat([df, df.sample(15)], ignore_index=True)
    df.to_csv(OUT / "plfs_demographics.csv", index=False)
    print(f"PLFS dataset:       {len(df):>6} rows  -> data/raw/plfs_demographics.csv")


def gen_worldbank():
    rows = []
    state_gdp_base = {s: np.random.uniform(4.5, 9.5) for s in STATES}
    for state, (base, region, _) in STATES.items():
        lit_base = np.random.uniform(55, 90)
        for yr in YEARS:
            t = (yr - 2015) / 11
            gdp = state_gdp_base[state] + np.random.normal(0, 0.8)
            if yr == 2020:
                gdp -= 6.5
            lit  = min(100, lit_base + t * 5 + np.random.normal(0, 0.8))
            hee  = min(100, 20 + t * 20 + np.random.normal(0, 2))
            skill_base = 100 - base * 0.9
            skl  = max(5, min(100, skill_base + t * 12 + np.random.normal(0, 2)))
            inet = min(100, 25 + t * 50 + np.random.normal(0, 3))
            rows.append({
                "state": state, "year": yr,
                "gdp_growth_pct": round(gdp, 2),
                "literacy_rate": round(lit, 2),
                "higher_education_enrolment": round(hee, 2),
                "skill_index": round(skl, 2),
                "internet_penetration": round(inet, 2),
            })
    df = pd.DataFrame(rows)
    idx_sample = np.random.choice(df.index, 30, replace=False)
    df.loc[idx_sample, "skill_index"] = np.nan
    df = pd.concat([df, df.sample(5)], ignore_index=True)
    df.to_csv(OUT / "worldbank_indicators.csv", index=False)
    print(f"World Bank dataset: {len(df):>6} rows  -> data/raw/worldbank_indicators.csv")


if __name__ == "__main__":
    print("Generating raw datasets ...\n")
    gen_ilo()
    gen_cmie()
    gen_plfs()
    gen_worldbank()
    print("\nAll datasets generated successfully!")
    print(f"Location: {OUT.resolve()}")
