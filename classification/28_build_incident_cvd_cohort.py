#!/usr/bin/env python3
"""Build incident HF, MI and CAD cohorts from UKB baseline, HES diagnosis and death exports."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ENDPOINTS = {
    "hf": ("I50",),
    "mi": ("I21", "I22"),
    "cad": ("I20", "I21", "I22", "I23", "I24", "I25"),
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--episodes", required=True)
    parser.add_argument("--diagnoses", required=True)
    parser.add_argument("--death", required=True)
    parser.add_argument("--admin-censor-date", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--omics-cases")
    parser.add_argument("--omics-controls")
    parser.add_argument("--landmark-days", type=int, default=730)
    return parser.parse_args()


def normalize_columns(frame):
    frame = frame.copy()
    frame.columns = [str(c).split(".")[-1].replace("participant_", "") for c in frame.columns]
    return frame


def read_csv(path):
    return normalize_columns(pd.read_csv(path, low_memory=False))


def normalize_eid(series):
    return series.astype(str).str.replace(r"\.0$", "", regex=True)


def normalize_icd(series):
    return series.fillna("").astype(str).str.upper().str.replace(r"[^A-Z0-9]", "", regex=True)


def select_omics_eids(cases_path, controls_path):
    paths = [p for p in [cases_path, controls_path] if p]
    if not paths:
        return None
    values = []
    for path in paths:
        frame = read_csv(path)
        if "eid" not in frame:
            raise KeyError(f"eid missing from {path}")
        values.append(normalize_eid(frame["eid"]))
    return set(pd.concat(values, ignore_index=True))


def validate_columns(frame, required, name):
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise KeyError(f"{name} missing columns: {missing}")


def aggregate_events(episodes, diagnoses):
    validate_columns(episodes, ["eid", "dnx_hesin_id", "admidate", "epistart"], "episodes")
    validate_columns(diagnoses, ["eid", "dnx_hesin_id", "diag_icd10"], "diagnoses")
    episodes = episodes.copy()
    diagnoses = diagnoses.copy()
    episodes["eid"] = normalize_eid(episodes["eid"])
    diagnoses["eid"] = normalize_eid(diagnoses["eid"])
    episodes["admidate"] = pd.to_datetime(episodes["admidate"], errors="coerce")
    episodes["epistart"] = pd.to_datetime(episodes["epistart"], errors="coerce")
    episodes["event_date"] = episodes[["epistart", "admidate"]].min(axis=1)
    episode_dates = episodes.groupby(["eid", "dnx_hesin_id"], as_index=False)["event_date"].min()
    diagnoses["icd10"] = normalize_icd(diagnoses["diag_icd10"])
    events = diagnoses.merge(episode_dates, on=["eid", "dnx_hesin_id"], how="left", validate="many_to_one")
    events = events.dropna(subset=["event_date"])
    for endpoint, prefixes in ENDPOINTS.items():
        events[endpoint] = events["icd10"].str.startswith(prefixes)
    return events


def first_event_dates(events):
    outputs = []
    for endpoint in ENDPOINTS:
        sub = events.loc[events[endpoint], ["eid", "event_date"]]
        first = sub.groupby("eid", as_index=False)["event_date"].min()
        first = first.rename(columns={"event_date": f"first_{endpoint}_date"})
        outputs.append(first)
    result = outputs[0]
    for frame in outputs[1:]:
        result = result.merge(frame, on="eid", how="outer")
    return result


def aggregate_death(death):
    validate_columns(death, ["eid", "date_of_death"], "death")
    death = death.copy()
    death["eid"] = normalize_eid(death["eid"])
    death["date_of_death"] = pd.to_datetime(death["date_of_death"], errors="coerce")
    return death.groupby("eid", as_index=False)["date_of_death"].min()


def endpoint_followup(cohort, endpoint, admin_censor, landmark_days):
    baseline = cohort["baseline_date"]
    event_date = cohort[f"first_{endpoint}_date"]
    death = cohort["date_of_death"]
    prevalent = event_date.notna() & (event_date <= baseline)
    postbaseline_event = event_date.notna() & (event_date > baseline) & (event_date <= admin_censor)
    event_before_death = postbaseline_event & (death.isna() | (event_date <= death))
    censor = pd.Series(admin_censor, index=cohort.index, dtype="datetime64[ns]")
    censor = pd.concat([censor.rename("admin"), death.rename("death")], axis=1).min(axis=1)
    observed_date = censor.copy()
    observed_date.loc[event_before_death] = event_date.loc[event_before_death]
    invalid = observed_date < baseline
    duration = (observed_date - baseline).dt.days.astype("float")
    duration.loc[invalid | baseline.isna()] = np.nan
    event = event_before_death.astype(int)
    event.loc[prevalent | invalid | baseline.isna()] = 0
    competing_death = (
        death.notna() & (death > baseline) & (death <= admin_censor) &
        (~event_before_death | (death < event_date))
    ).astype(int)
    competing_death.loc[prevalent | invalid | baseline.isna()] = 0
    landmark = baseline + pd.to_timedelta(landmark_days, unit="D")
    eligible_landmark = (~prevalent) & baseline.notna() & (censor >= landmark) & (~event_before_death | (event_date > landmark))
    event_landmark = eligible_landmark & event_before_death & (event_date > landmark)
    landmark_end = censor.copy()
    landmark_end.loc[event_landmark] = event_date.loc[event_landmark]
    landmark_duration = (landmark_end - landmark).dt.days.astype("float")
    landmark_duration.loc[~eligible_landmark] = np.nan
    return {
        f"prevalent_{endpoint}": prevalent.astype(int),
        f"incident_{endpoint}": event,
        f"competing_death_{endpoint}": competing_death,
        f"followup_days_{endpoint}": duration,
        f"eligible_landmark_{endpoint}": eligible_landmark.astype(int),
        f"incident_landmark_{endpoint}": event_landmark.astype(int),
        f"followup_landmark_days_{endpoint}": landmark_duration,
    }


def main():
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    admin_censor = pd.Timestamp(args.admin_censor_date)
    if pd.isna(admin_censor):
        raise ValueError("Invalid administrative censor date")

    baseline = read_csv(args.baseline)
    validate_columns(baseline, ["eid", "p53_i0"], "baseline")
    baseline["eid"] = normalize_eid(baseline["eid"])
    baseline["baseline_date"] = pd.to_datetime(baseline["p53_i0"], errors="coerce")
    baseline = baseline.sort_values("baseline_date").drop_duplicates("eid", keep="first")
    omics_eids = select_omics_eids(args.omics_cases, args.omics_controls)
    if omics_eids is not None:
        baseline = baseline[baseline["eid"].isin(omics_eids)].copy()

    episodes = read_csv(args.episodes)
    diagnoses = read_csv(args.diagnoses)
    death = read_csv(args.death)
    events = aggregate_events(episodes, diagnoses)
    first = first_event_dates(events)
    deaths = aggregate_death(death)
    cohort = baseline.merge(first, on="eid", how="left").merge(deaths, on="eid", how="left")

    if (cohort["baseline_date"] > admin_censor).any():
        raise ValueError("Administrative censor date precedes at least one baseline date")
    for endpoint in ENDPOINTS:
        additions = endpoint_followup(cohort, endpoint, admin_censor, args.landmark_days)
        for name, values in additions.items():
            cohort[name] = values

    cohort.to_parquet(out / "incident_cvd_cohort.parquet", index=False)
    cohort.to_csv(out / "incident_cvd_cohort.csv", index=False)
    summary = {
        "status": "completed",
        "admin_censor_date": str(admin_censor.date()),
        "landmark_days": args.landmark_days,
        "n_participants": int(len(cohort)),
        "n_missing_baseline_date": int(cohort["baseline_date"].isna().sum()),
        "n_deaths_after_baseline": int(((cohort["date_of_death"] > cohort["baseline_date"]) & (cohort["date_of_death"] <= admin_censor)).sum()),
        "endpoints": {},
        "interpretation_boundary": "Incident hospitalization outcomes from HES ICD-10 dates; cause-specific and competing-risk modeling require a prespecified administrative censor date and external validation.",
    }
    for endpoint in ENDPOINTS:
        at_risk = cohort[f"prevalent_{endpoint}"] == 0
        summary["endpoints"][endpoint] = {
            "prevalent_excluded": int(cohort[f"prevalent_{endpoint}"].sum()),
            "at_risk": int(at_risk.sum()),
            "incident_events": int(cohort.loc[at_risk, f"incident_{endpoint}"].sum()),
            "competing_deaths": int(cohort.loc[at_risk, f"competing_death_{endpoint}"].sum()),
            "landmark_eligible": int(cohort[f"eligible_landmark_{endpoint}"].sum()),
            "landmark_events": int(cohort[f"incident_landmark_{endpoint}"].sum()),
        }
    (out / "incident_cvd_cohort_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
