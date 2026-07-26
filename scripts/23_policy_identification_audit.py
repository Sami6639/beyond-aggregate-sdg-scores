from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS
from scipy import stats


PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "raw_data"
PROCESSED_DIR = PROJECT_DIR / "processed_data"
TABLE_DIR = PROJECT_DIR / "outputs" / "tables"
LOG_DIR = PROJECT_DIR / "outputs" / "logs"
FIGURE_DIR = PROJECT_DIR / "outputs" / "figures"

for directory in [RAW_DIR, PROCESSED_DIR, TABLE_DIR, LOG_DIR, FIGURE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

API_BASE = "https://www.itu.int/net4/itu-d/metrics/api/v1.1"
API_SOURCE_PAGE = "https://app.gen5.digital/tracker/about"
OUTCOME_FILE = RAW_DIR / "owid_happiness_cantril_ladder.csv"
SDG_PANEL_FILE = PROCESSED_DIR / "master_panel_annual_stable_2015_2023.csv"

CANDIDATE_POLICIES = {
    1: "Separate telecom/ICT regulator",
    5: "Mandatory public consultation before regulatory decisions",
    27: "Mobile infrastructure sharing permitted",
    28: "Infrastructure sharing mandated",
    33: "Fixed-line number portability",
    34: "Mobile number portability",
    36: "National plan involving broadband",
}

EVENT_MIN = -4
EVENT_MAX = 3
REFERENCE_EVENT = -1
MIN_COHORT_YEAR = 2014
MAX_COHORT_YEAR = 2020
MIN_PRE_TRACKER_WAVES = 3
MIN_TREATED_COUNTRIES = 10
MIN_COHORTS = 2


def api_get(path: str, params: dict | None = None, retries: int = 4):
    url = f"{API_BASE}{path}"
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    error: Exception | None = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "Q1-policy-identification-audit/1.0"},
            )
            with urllib.request.urlopen(request, timeout=90) as response:
                return json.load(response)
        except Exception as exc:  # pragma: no cover - network retry
            error = exc
            time.sleep(2**attempt)
    raise RuntimeError(f"ITU API request failed after {retries} attempts: {url}") from error


def download_itu_tracker() -> tuple[pd.DataFrame, pd.DataFrame]:
    years = api_get("/tracker/years")
    countries = pd.DataFrame(api_get("/tracker/countries"))
    iso_lookup = countries.set_index("country")["isoCode"].to_dict()
    iso_lookup.update(
        {
            "Hong Kong, China": "HKG",
            "Palau": "PLW",
            "Turkey": "TUR",
        }
    )
    rows: list[dict] = []
    indicator_metadata: dict[int, dict] = {}

    entries = api_get(
        "/tracker/entries",
        {
            "years": json.dumps([int(year) for year in years]),
            "brief": "false",
        },
    )
    print(
        f"ITU Tracker bulk download: {len(entries)} country-year records",
        flush=True,
    )
    for entry in entries:
        country = entry.get("country")
        row = {
            "country_itu": country,
            "iso3c": iso_lookup.get(country),
            "year": int(entry["year"]),
            "region_itu": entry.get("region"),
            "generation": entry.get("generation"),
            "overall_score": entry.get("overallScore"),
            "regulatory_authority_score": entry.get(
                "regulatoryAuthorityScore"
            ),
            "regulatory_mandate_score": entry.get(
                "regulatoryMandateScore"
            ),
            "regulatory_regime_score": entry.get("regulatoryRegimeScore"),
            "competition_framework_score": entry.get(
                "competitionFrameworkScore"
            ),
        }
        for section in [
            "regulatoryAuthority",
            "regulatoryMandate",
            "regulatoryRegime",
            "competitionFramework",
        ]:
            for indicator in entry.get(section, []) or []:
                indicator_id = int(indicator["id"])
                row[f"indicator_{indicator_id}_score"] = indicator.get(
                    "value"
                )
                row[f"indicator_{indicator_id}_description"] = indicator.get(
                    "description"
                )
                indicator_metadata[indicator_id] = {
                    "indicator_id": indicator_id,
                    "section": section,
                    "area": indicator.get("area"),
                }
        rows.append(row)

    tracker = pd.DataFrame(rows)
    tracker["canonical_name_priority"] = (
        tracker["country_itu"].eq("Türkiye").astype(int)
    )
    tracker = (
        tracker.sort_values(
            ["iso3c", "year", "canonical_name_priority"],
            ascending=[True, True, False],
        )
        .drop_duplicates(["iso3c", "year"], keep="first")
        .drop(columns="canonical_name_priority")
    )
    metadata = pd.DataFrame(indicator_metadata.values()).sort_values(
        "indicator_id"
    )
    tracker.to_csv(PROCESSED_DIR / "itu_tracker_2007_2024.csv", index=False)
    metadata.to_csv(
        PROCESSED_DIR / "itu_tracker_indicator_metadata.csv",
        index=False,
    )
    countries.to_csv(PROCESSED_DIR / "itu_tracker_country_lookup.csv", index=False)
    return tracker, metadata


def load_or_download_tracker() -> tuple[pd.DataFrame, pd.DataFrame]:
    tracker_path = PROCESSED_DIR / "itu_tracker_2007_2024.csv"
    metadata_path = PROCESSED_DIR / "itu_tracker_indicator_metadata.csv"
    if tracker_path.exists() and metadata_path.exists():
        tracker = pd.read_csv(tracker_path)
        historical_iso = {
            "Hong Kong, China": "HKG",
            "Palau": "PLW",
            "Turkey": "TUR",
        }
        tracker["iso3c"] = tracker["iso3c"].fillna(
            tracker["country_itu"].map(historical_iso)
        )
        tracker["canonical_name_priority"] = (
            tracker["country_itu"].eq("Türkiye").astype(int)
        )
        tracker = (
            tracker.sort_values(
                ["iso3c", "year", "canonical_name_priority"],
                ascending=[True, True, False],
            )
            .drop_duplicates(["iso3c", "year"], keep="first")
            .drop(columns="canonical_name_priority")
        )
        tracker.to_csv(tracker_path, index=False)
        metadata = pd.read_csv(metadata_path)
        return tracker, metadata
    return download_itu_tracker()


def load_outcomes_and_controls() -> pd.DataFrame:
    happiness = pd.read_csv(OUTCOME_FILE).rename(
        columns={
            "Code": "iso3c",
            "Year": "year",
            "Entity": "country_owid",
            "Self-reported life satisfaction": "happiness",
        }
    )
    happiness = happiness.dropna(subset=["iso3c", "year", "happiness"]).copy()
    happiness["year"] = happiness["year"].astype(int)

    control_files = {
        "log_gdp_ppp_pc": "wb_NY.GDP.PCAP.PP.KD.csv",
        "unemployment": "wb_SL.UEM.TOTL.ZS.csv",
        "inflation": "wb_FP.CPI.TOTL.ZG.csv",
        "population": "wb_SP.POP.TOTL.csv",
    }
    panel = happiness
    for target_name, file_name in control_files.items():
        raw = pd.read_csv(PROCESSED_DIR / file_name)
        value = raw[["iso3c", "year", "value"]].rename(
            columns={"value": target_name}
        )
        panel = panel.merge(value, on=["iso3c", "year"], how="left")

    panel["log_gdp_ppp_pc"] = np.log(panel["log_gdp_ppp_pc"])
    panel["log_population"] = np.log(panel["population"])
    return panel.sort_values(["iso3c", "year"]).reset_index(drop=True)


def make_policy_histories(
    tracker: pd.DataFrame,
    indicator_id: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    score_column = f"indicator_{indicator_id}_score"
    history = tracker[["iso3c", "country_itu", "year", score_column]].copy()
    history[score_column] = pd.to_numeric(history[score_column], errors="coerce")
    history = history.dropna(subset=["iso3c", "year", score_column])
    history["adopted"] = (history[score_column] >= 1.999).astype(int)
    history = history.sort_values(["iso3c", "year"])

    country_rows = []
    for iso3c, group in history.groupby("iso3c"):
        group = group.sort_values("year")
        clean_cohort = np.nan
        adoption_years = group.loc[group["adopted"].eq(1), "year"]
        first_observed_adoption = (
            int(adoption_years.min()) if len(adoption_years) else np.nan
        )
        for row in group.itertuples(index=False):
            cohort = int(row.year)
            if not (MIN_COHORT_YEAR <= cohort <= MAX_COHORT_YEAR):
                continue
            before = group.loc[group["year"] < cohort]
            after = group.loc[group["year"] >= cohort]
            if (
                row.adopted == 1
                and len(before) >= MIN_PRE_TRACKER_WAVES
                and (before["adopted"] == 0).all()
                and (after["adopted"] == 1).all()
            ):
                clean_cohort = cohort
                break

        ever_adopted = bool((group["adopted"] == 1).any())
        reversals = int(
            (
                group["adopted"].diff().fillna(0).astype(int)
                .eq(-1)
            ).sum()
        )
        country_rows.append(
            {
                "iso3c": iso3c,
                "country_itu": group["country_itu"].iloc[0],
                "clean_cohort": clean_cohort,
                "first_observed_adoption": first_observed_adoption,
                "ever_adopted": ever_adopted,
                "reversal_count": reversals,
                "tracker_waves": int(len(group)),
                "first_tracker_year": int(group["year"].min()),
                "last_tracker_year": int(group["year"].max()),
            }
        )
    return history, pd.DataFrame(country_rows)


def build_stacked_sample(
    annual_panel: pd.DataFrame,
    country_policy: pd.DataFrame,
    control_mode: str = "not_yet_or_never",
) -> pd.DataFrame:
    cohorts = (
        country_policy.dropna(subset=["clean_cohort"])
        .groupby("clean_cohort")["iso3c"]
        .nunique()
    )
    cohorts = cohorts.loc[cohorts >= 3].index.astype(int).tolist()
    if not cohorts:
        return pd.DataFrame()

    stacks = []
    for cohort in cohorts:
        start_year = cohort + EVENT_MIN
        end_year = cohort + EVENT_MAX
        treated = set(
            country_policy.loc[
                country_policy["clean_cohort"].eq(cohort),
                "iso3c",
            ]
        )
        if control_mode == "not_yet_or_never":
            control_mask = (
                country_policy["first_observed_adoption"].isna()
                | country_policy["first_observed_adoption"].gt(end_year)
            )
        elif control_mode == "never":
            control_mask = country_policy["first_observed_adoption"].isna()
        else:
            raise ValueError(f"Unknown control mode: {control_mode}")
        eligible_controls = set(country_policy.loc[control_mask, "iso3c"])
        eligible = treated | eligible_controls
        stack = annual_panel.loc[
            annual_panel["iso3c"].isin(eligible)
            & annual_panel["year"].between(start_year, end_year)
        ].copy()
        if stack.empty:
            continue
        stack["stack_cohort"] = cohort
        stack["stack_treated"] = stack["iso3c"].isin(treated).astype(int)
        stack["event_time"] = stack["year"] - cohort
        stack["stack_entity"] = (
            stack["iso3c"] + "_c" + stack["stack_cohort"].astype(str)
        )
        stack["stack_time"] = (
            stack["stack_cohort"].astype(int) * 10000
            + stack["year"].astype(int)
        )
        stacks.append(stack)
    if not stacks:
        return pd.DataFrame()
    return pd.concat(stacks, ignore_index=True)


def fit_event_study(
    stacked: pd.DataFrame,
    outcome: str,
    controls: list[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    controls = controls or []
    event_columns: list[str] = []
    for event_time in range(EVENT_MIN, EVENT_MAX + 1):
        if event_time == REFERENCE_EVENT:
            continue
        label = f"event_m{abs(event_time)}" if event_time < 0 else f"event_p{event_time}"
        stacked[label] = (
            (stacked["stack_treated"] == 1)
            & (stacked["event_time"] == event_time)
        ).astype(float)
        event_columns.append(label)

    needed = [
        outcome,
        "stack_entity",
        "stack_time",
        "iso3c",
        "stack_treated",
        "stack_cohort",
        *event_columns,
        *controls,
    ]
    sample = stacked[needed].dropna().copy()
    treated_countries = sample.loc[
        sample["stack_treated"].eq(1), "iso3c"
    ].nunique()
    cohorts = sample.loc[
        sample["stack_treated"].eq(1), "stack_cohort"
    ].nunique()
    if treated_countries < MIN_TREATED_COUNTRIES or cohorts < MIN_COHORTS:
        raise ValueError(
            f"Insufficient treated support: {treated_countries} countries, "
            f"{cohorts} cohorts"
        )

    indexed = sample.set_index(["stack_entity", "stack_time"]).sort_index()
    regressors = event_columns + controls
    clusters = pd.DataFrame(
        {"country_cluster": pd.Categorical(indexed["iso3c"]).codes},
        index=indexed.index,
    )
    model = PanelOLS(
        indexed[outcome],
        indexed[regressors],
        entity_effects=True,
        time_effects=True,
        drop_absorbed=True,
    )
    result = model.fit(
        cov_type="clustered",
        clusters=clusters,
        debiased=True,
    )

    rows = []
    for event_time in range(EVENT_MIN, EVENT_MAX + 1):
        if event_time == REFERENCE_EVENT:
            rows.append(
                {
                    "event_time": event_time,
                    "coefficient": 0.0,
                    "std_error": 0.0,
                    "p_value": np.nan,
                    "ci_lower_95": 0.0,
                    "ci_upper_95": 0.0,
                }
            )
            continue
        label = f"event_m{abs(event_time)}" if event_time < 0 else f"event_p{event_time}"
        coefficient = float(result.params[label])
        standard_error = float(result.std_errors[label])
        rows.append(
            {
                "event_time": event_time,
                "coefficient": coefficient,
                "std_error": standard_error,
                "p_value": float(result.pvalues[label]),
                "ci_lower_95": coefficient - 1.96 * standard_error,
                "ci_upper_95": coefficient + 1.96 * standard_error,
            }
        )

    pre_labels = [
        f"event_m{abs(event_time)}"
        for event_time in range(EVENT_MIN, REFERENCE_EVENT)
    ]
    pre_labels = [label for label in pre_labels if label in result.params.index]
    restriction = np.zeros((len(pre_labels), len(result.params)))
    for row_index, label in enumerate(pre_labels):
        restriction[row_index, result.params.index.get_loc(label)] = 1.0
    wald = result.wald_test(restriction) if pre_labels else None

    post_labels = [
        f"event_p{event_time}"
        for event_time in range(0, EVENT_MAX + 1)
        if f"event_p{event_time}" in result.params.index
    ]
    post_coefficients = result.params[post_labels].to_numpy(dtype=float)
    post_covariance = result.cov.loc[post_labels, post_labels].to_numpy(dtype=float)
    post_weights = np.repeat(1 / len(post_labels), len(post_labels))
    average_post = float(post_weights @ post_coefficients)
    average_post_se = float(
        np.sqrt(post_weights @ post_covariance @ post_weights)
    )
    average_post_t = average_post / average_post_se
    average_post_p = float(
        2 * stats.t.sf(abs(average_post_t), df=max(result.df_resid, 1))
    )

    summary = {
        "outcome": outcome,
        "controls": ", ".join(controls) if controls else "none",
        "observations": int(result.nobs),
        "countries": int(sample["iso3c"].nunique()),
        "treated_countries": int(treated_countries),
        "cohorts": int(cohorts),
        "pretrend_wald_statistic": (
            float(np.asarray(wald.stat).squeeze()) if wald is not None else np.nan
        ),
        "pretrend_p_value": float(wald.pval) if wald is not None else np.nan,
        "average_post_effect": average_post,
        "average_post_std_error": average_post_se,
        "average_post_p_value": average_post_p,
        "within_r2": float(result.rsquared_within),
    }
    return pd.DataFrame(rows), summary


def build_sdg_outcomes() -> pd.DataFrame:
    sdg = pd.read_csv(SDG_PANEL_FILE)
    strict = (
        sdg["strict_coverage_sample"].astype(str).str.lower().isin(["true", "1"])
    )
    sdg = sdg.loc[strict].copy()
    sdg["productive_capacity_portfolio"] = sdg[
        [
            "goal7_score_stable",
            "goal8_score_stable",
            "goal9_score_stable",
        ]
    ].mean(axis=1)
    return sdg[
        [
            "iso3c",
            "year",
            "happiness",
            "goal9_score_stable",
            "productive_capacity_portfolio",
        ]
    ]


def run_policy_screen() -> None:
    tracker, metadata = load_or_download_tracker()
    annual = load_outcomes_and_controls()
    sdg_outcomes = build_sdg_outcomes()

    data_quality = {
        "source": "ITU ICT Regulatory Tracker API",
        "source_page": API_SOURCE_PAGE,
        "access_date": pd.Timestamp.today().date().isoformat(),
        "tracker_rows": int(len(tracker)),
        "tracker_countries": int(tracker["iso3c"].nunique()),
        "tracker_years": sorted(tracker["year"].dropna().astype(int).unique().tolist()),
        "duplicate_country_years": int(
            tracker.duplicated(["iso3c", "year"]).sum()
        ),
        "missing_iso3c_rows": int(tracker["iso3c"].isna().sum()),
        "indicator_count": int(metadata["indicator_id"].nunique()),
        "happiness_rows": int(len(annual)),
        "happiness_countries": int(annual["iso3c"].nunique()),
        "happiness_year_min": int(annual["year"].min()),
        "happiness_year_max": int(annual["year"].max()),
        "identification_warning": (
            "Tracker adoption is first-observed rather than exact legal enactment "
            "timing; indicators record the existence/features of regulation, not "
            "implementation quality or exogenous assignment."
        ),
    }

    screening_rows = []
    all_event_rows = []
    all_model_rows = []
    policy_country_rows = []

    for indicator_id, policy_name in CANDIDATE_POLICIES.items():
        history, country_policy = make_policy_histories(tracker, indicator_id)
        country_policy["indicator_id"] = indicator_id
        country_policy["policy_name"] = policy_name
        policy_country_rows.append(country_policy)

        cohort_counts = (
            country_policy.dropna(subset=["clean_cohort"])
            .groupby("clean_cohort")["iso3c"]
            .nunique()
            .sort_index()
        )
        stacked = build_stacked_sample(annual, country_policy)
        screen = {
            "indicator_id": indicator_id,
            "policy_name": policy_name,
            "countries_with_history": int(country_policy["iso3c"].nunique()),
            "ever_adopted_countries": int(country_policy["ever_adopted"].sum()),
            "countries_with_reversal": int(
                country_policy["reversal_count"].gt(0).sum()
            ),
            "clean_adopters_2014_2020": int(
                country_policy["clean_cohort"].notna().sum()
            ),
            "clean_cohort_count": int(len(cohort_counts)),
            "clean_cohort_distribution": json.dumps(
                {int(key): int(value) for key, value in cohort_counts.items()}
            ),
        }

        try:
            event_results, model_summary = fit_event_study(
                stacked,
                "happiness",
            )
            event_results["indicator_id"] = indicator_id
            event_results["policy_name"] = policy_name
            event_results["outcome"] = "happiness"
            event_results["specification"] = "unadjusted_stacked_event_study"
            all_event_rows.append(event_results)
            model_summary.update(
                {
                    "indicator_id": indicator_id,
                    "policy_name": policy_name,
                    "specification": "unadjusted_stacked_event_study",
                }
            )
            all_model_rows.append(model_summary)
            screen.update(
                {
                    "event_study_estimable": True,
                    "treated_countries_in_model": model_summary[
                        "treated_countries"
                    ],
                    "model_cohorts": model_summary["cohorts"],
                    "pretrend_p_value": model_summary["pretrend_p_value"],
                    "average_post_effect": model_summary[
                        "average_post_effect"
                    ],
                    "average_post_p_value": model_summary[
                        "average_post_p_value"
                    ],
                }
            )
        except Exception as exc:
            screen.update(
                {
                    "event_study_estimable": False,
                    "failure_reason": str(exc),
                }
            )
        screening_rows.append(screen)

    screening = pd.DataFrame(screening_rows)
    model_summaries = pd.DataFrame(all_model_rows)
    event_results = (
        pd.concat(all_event_rows, ignore_index=True)
        if all_event_rows
        else pd.DataFrame()
    )
    policy_country = pd.concat(policy_country_rows, ignore_index=True)

    screening["design_pass"] = (
        screening["event_study_estimable"].fillna(False)
        & screening["clean_adopters_2014_2020"].ge(MIN_TREATED_COUNTRIES)
        & screening["clean_cohort_count"].ge(MIN_COHORTS)
        & screening["pretrend_p_value"].ge(0.10)
    )
    screening["design_rank"] = (
        screening["design_pass"].astype(int) * 1_000_000
        + screening["clean_adopters_2014_2020"].fillna(0) * 1_000
        + screening["pretrend_p_value"].fillna(-1)
    )
    screening = screening.sort_values("design_rank", ascending=False)

    theory_preferred = screening.loc[
        screening["indicator_id"].eq(36) & screening["design_pass"]
    ]
    selected = (
        theory_preferred.iloc[0]
        if len(theory_preferred)
        else (screening.iloc[0] if len(screening) else None)
    )
    selected_indicator = (
        int(selected["indicator_id"])
        if selected is not None and bool(selected["design_pass"])
        else None
    )

    mechanism_rows = []
    mechanism_events = []
    sensitivity_rows = []
    sensitivity_events = []
    if selected_indicator is not None:
        _, selected_country_policy = make_policy_histories(
            tracker,
            selected_indicator,
        )
        selected_policy_name = CANDIDATE_POLICIES[selected_indicator]
        selected_stacked = build_stacked_sample(annual, selected_country_policy)
        sensitivity_specs = [
            (
                "macro_control_sensitivity",
                selected_stacked,
                ["log_gdp_ppp_pc", "unemployment", "inflation"],
            ),
            (
                "never_treated_controls",
                build_stacked_sample(
                    annual,
                    selected_country_policy,
                    control_mode="never",
                ),
                [],
            ),
        ]
        for specification, sensitivity_sample, controls in sensitivity_specs:
            try:
                events, summary = fit_event_study(
                    sensitivity_sample,
                    "happiness",
                    controls=controls,
                )
                events["indicator_id"] = selected_indicator
                events["policy_name"] = selected_policy_name
                events["outcome"] = "happiness"
                events["specification"] = specification
                sensitivity_events.append(events)
                summary.update(
                    {
                        "indicator_id": selected_indicator,
                        "policy_name": selected_policy_name,
                        "specification": specification,
                    }
                )
                sensitivity_rows.append(summary)
            except Exception as exc:
                sensitivity_rows.append(
                    {
                        "indicator_id": selected_indicator,
                        "policy_name": selected_policy_name,
                        "outcome": "happiness",
                        "specification": specification,
                        "failure_reason": str(exc),
                    }
                )

        selected_cohorts = sorted(
            selected_stacked.loc[
                selected_stacked["stack_treated"].eq(1),
                "stack_cohort",
            ].unique()
        )
        for omitted_cohort in selected_cohorts:
            specification = f"leave_cohort_{int(omitted_cohort)}_out"
            sensitivity_sample = selected_stacked.loc[
                selected_stacked["stack_cohort"].ne(omitted_cohort)
            ].copy()
            try:
                events, summary = fit_event_study(
                    sensitivity_sample,
                    "happiness",
                )
                events["indicator_id"] = selected_indicator
                events["policy_name"] = selected_policy_name
                events["outcome"] = "happiness"
                events["specification"] = specification
                sensitivity_events.append(events)
                summary.update(
                    {
                        "indicator_id": selected_indicator,
                        "policy_name": selected_policy_name,
                        "specification": specification,
                    }
                )
                sensitivity_rows.append(summary)
            except Exception as exc:
                sensitivity_rows.append(
                    {
                        "indicator_id": selected_indicator,
                        "policy_name": selected_policy_name,
                        "outcome": "happiness",
                        "specification": specification,
                        "failure_reason": str(exc),
                    }
                )

        for outcome in ["goal9_score_stable", "productive_capacity_portfolio"]:
            stacked_sdg = build_stacked_sample(sdg_outcomes, selected_country_policy)
            try:
                events, summary = fit_event_study(stacked_sdg, outcome)
                events["indicator_id"] = selected_indicator
                events["policy_name"] = CANDIDATE_POLICIES[selected_indicator]
                events["outcome"] = outcome
                events["specification"] = "sdg_mechanism_stacked_event_study"
                mechanism_events.append(events)
                summary.update(
                    {
                        "indicator_id": selected_indicator,
                        "policy_name": CANDIDATE_POLICIES[selected_indicator],
                        "specification": "sdg_mechanism_stacked_event_study",
                    }
                )
                mechanism_rows.append(summary)
            except Exception as exc:
                mechanism_rows.append(
                    {
                        "indicator_id": selected_indicator,
                        "policy_name": CANDIDATE_POLICIES[selected_indicator],
                        "outcome": outcome,
                        "specification": "sdg_mechanism_stacked_event_study",
                        "failure_reason": str(exc),
                    }
                )

    screening.drop(columns=["design_rank"]).to_csv(
        TABLE_DIR / "table_policy_identification_screen.csv",
        index=False,
    )
    model_summaries.to_csv(
        TABLE_DIR / "table_policy_event_study_summaries.csv",
        index=False,
    )
    event_results.to_csv(
        TABLE_DIR / "table_policy_event_study_dynamics.csv",
        index=False,
    )
    policy_country.to_csv(
        TABLE_DIR / "table_policy_country_adoption_audit.csv",
        index=False,
    )
    pd.DataFrame(mechanism_rows).to_csv(
        TABLE_DIR / "table_policy_mechanism_summaries.csv",
        index=False,
    )
    if mechanism_events:
        pd.concat(mechanism_events, ignore_index=True).to_csv(
            TABLE_DIR / "table_policy_mechanism_dynamics.csv",
            index=False,
        )
    pd.DataFrame(sensitivity_rows).to_csv(
        TABLE_DIR / "table_policy_sensitivity_summaries.csv",
        index=False,
    )
    if sensitivity_events:
        pd.concat(sensitivity_events, ignore_index=True).to_csv(
            TABLE_DIR / "table_policy_sensitivity_dynamics.csv",
            index=False,
        )

    audit_summary = {
        **data_quality,
        "candidate_policy_count": len(CANDIDATE_POLICIES),
        "designs_passing_prespecified_gate": int(
            screening["design_pass"].sum()
        ),
        "selected_indicator_id": selected_indicator,
        "selected_policy": (
            CANDIDATE_POLICIES[selected_indicator]
            if selected_indicator is not None
            else None
        ),
        "evidence_classification": (
            "Exploratory quasi-experimental evidence; exact enactment dates and "
            "policy implementation verification remain required before a causal "
            "policy-effect claim."
            if selected_indicator is not None
            else "No candidate passed the prespecified design gate."
        ),
    }
    with open(
        LOG_DIR / "policy_identification_audit_summary.json",
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(audit_summary, handle, indent=2, ensure_ascii=False)

    print("\nPolicy identification screen")
    display_columns = [
        "indicator_id",
        "policy_name",
        "clean_adopters_2014_2020",
        "clean_cohort_count",
        "pretrend_p_value",
        "average_post_effect",
        "average_post_p_value",
        "design_pass",
    ]
    print(screening[display_columns].to_string(index=False))
    print("\nAudit summary")
    print(json.dumps(audit_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    run_policy_screen()
