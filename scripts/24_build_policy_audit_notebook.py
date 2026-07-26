from __future__ import annotations

import ast
import base64
import contextlib
import io
from pathlib import Path

import matplotlib.pyplot as plt
import nbformat as nbf


PROJECT_DIR = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = PROJECT_DIR / "analysis"
NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
NOTEBOOK_PATH = NOTEBOOK_DIR / "Beyond_Aggregate_SDG_Scores_Policy_Identification_Audit.ipynb"


def markdown(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


notebook = nbf.v4.new_notebook()
notebook["metadata"] = {
    "title": "Policy-Identification Audit for Beyond Aggregate SDG Scores",
    "kernelspec": {
        "display_name": "Policy Audit Python",
        "language": "python",
        "name": "policy-audit",
    },
    "language_info": {"name": "python", "version": "3.12"},
}

notebook["cells"] = [
    markdown(
        """
# Policy-Identification Audit: Productive Capacity and Life Satisfaction

**Companion manuscript:** *Beyond Aggregate SDG Scores: The Productive Capacity Portfolio and Life Satisfaction Across 148 Countries*

## tl;dr

The audit screens seven ITU digital-regulation indicators without selecting a
policy on the basis of statistical significance. The theory-preferred
candidate is the adoption of a national plan involving broadband. The cleaned
ITU panel contains 3,082 country-year records for 194 economies across 16
survey waves, with no duplicate country-years or unresolved ISO codes.

Twenty-five economies meet the clean-adoption rule for broadband plans during
2014–2020. The estimable stacked event study contains 16 treated economies in
four cohorts. Joint pre-treatment coefficients are not statistically
distinguishable from zero (p = 0.762), while the average post-adoption
difference in life satisfaction is positive but imprecise (0.199 points,
SE = 0.126, p = 0.116). The estimate remains positive when each cohort is
removed in turn, but it attenuates after adding contemporaneous macroeconomic
controls. Neither SDG 9 nor the productive-capacity portfolio provides a
statistically precise mechanism.

The analysis therefore does **not** establish a causal policy effect. It
supports a focused identification agenda: verify exact legal enactment dates,
measure implementation intensity, and pre-specify concurrent-policy controls
before promoting the exercise into the manuscript's principal evidence.
"""
    ),
    markdown(
        """
## Context & Methods

### Key assumptions

- ITU policy scores record the existence and features of regulatory
  arrangements, not implementation quality.
- Treatment timing is the first survey wave in which a policy is observed at
  the full-adoption score; it is not necessarily the exact legal enactment
  date.
- Clean adopters must be untreated in all earlier observed waves and treated
  in all subsequent waves.
- The stacked event study uses never-treated and not-yet-treated controls,
  country-by-stack fixed effects, stack-by-year fixed effects, and standard
  errors clustered by the original country.
- Event time −1 is the reference period. The displayed post-adoption estimate
  is the equal-weighted mean of event times 0 through 3.
"""
    ),
    code(
        """
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_DIR = Path.cwd().parent if Path.cwd().name == "analysis" else Path.cwd()
if not (PROJECT_DIR / "outputs").exists():
    PROJECT_DIR = Path("Not_All_SDG_2025_Q1_Enhanced").resolve()

TABLE_DIR = PROJECT_DIR / "outputs" / "tables"
LOG_DIR = PROJECT_DIR / "outputs" / "logs"

screen = pd.read_csv(TABLE_DIR / "table_policy_identification_screen.csv")
summaries = pd.read_csv(TABLE_DIR / "table_policy_event_study_summaries.csv")
dynamics = pd.read_csv(TABLE_DIR / "table_policy_event_study_dynamics.csv")
sensitivity = pd.read_csv(TABLE_DIR / "table_policy_sensitivity_summaries.csv")
mechanisms = pd.read_csv(TABLE_DIR / "table_policy_mechanism_summaries.csv")
with open(LOG_DIR / "policy_identification_audit_summary.json", encoding="utf-8") as handle:
    audit = json.load(handle)
"""
    ),
    markdown("## Data"),
    code(
        """
pd.DataFrame(
    {
        "Metric": [
            "ITU country-year records",
            "ITU economies",
            "ITU survey waves",
            "Duplicate country-years",
            "Unresolved ISO codes",
            "Policy indicators screened",
        ],
        "Value": [
            audit["tracker_rows"],
            audit["tracker_countries"],
            len(audit["tracker_years"]),
            audit["duplicate_country_years"],
            audit["missing_iso3c_rows"],
            audit["candidate_policy_count"],
        ],
    }
)
"""
    ),
    markdown("## Results"),
    code(
        """
screen[
    [
        "indicator_id",
        "policy_name",
        "clean_adopters_2014_2020",
        "clean_cohort_count",
        "pretrend_p_value",
        "average_post_effect",
        "average_post_p_value",
        "design_pass",
    ]
].round(3)
"""
    ),
    code(
        """
broadband_summary = summaries.loc[summaries["indicator_id"].eq(36)]
broadband_summary[
    [
        "observations",
        "countries",
        "treated_countries",
        "cohorts",
        "pretrend_p_value",
        "average_post_effect",
        "average_post_std_error",
        "average_post_p_value",
    ]
].round(3)
"""
    ),
    code(
        """
broadband = dynamics.loc[dynamics["indicator_id"].eq(36)].sort_values("event_time")
fig, ax = plt.subplots(figsize=(7.4, 4.6))
ax.axhline(0, color="#444444", linewidth=1)
ax.axvline(-0.5, color="#999999", linewidth=1, linestyle="--")
ax.errorbar(
    broadband["event_time"],
    broadband["coefficient"],
    yerr=1.96 * broadband["std_error"],
    fmt="o-",
    color="#175d8d",
    ecolor="#79a9c8",
    capsize=4,
    linewidth=1.6,
)
ax.set_title("Life Satisfaction Around First-Observed Broadband-Plan Adoption")
ax.set_xlabel("Event time (year −1 is the reference)")
ax.set_ylabel("Difference in life-satisfaction points")
ax.set_xticks(range(-4, 4))
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()
"""
    ),
    markdown("### Sensitivity and mechanism checks"),
    code(
        """
sensitivity[
    [
        "specification",
        "observations",
        "treated_countries",
        "cohorts",
        "pretrend_p_value",
        "average_post_effect",
        "average_post_std_error",
        "average_post_p_value",
    ]
].round(3)
"""
    ),
    code(
        """
mechanisms[
    [
        "outcome",
        "observations",
        "treated_countries",
        "cohorts",
        "pretrend_p_value",
        "average_post_effect",
        "average_post_std_error",
        "average_post_p_value",
    ]
].round(3)
"""
    ),
    markdown(
        """
## Takeaways

1. **The data pass the mechanical quality checks after canonical country-name
   reconciliation.** The ITU extract has no duplicate country-years or missing
   ISO identifiers.
2. **Broadband-plan adoption is the most theory-aligned candidate, not the
   most statistically favorable candidate.** This preserves the paper's SDG 9
   mechanism and avoids outcome-driven policy selection.
3. **The reduced-form pattern is positive but not conclusive.** The baseline
   post-adoption estimate is 0.199 life-satisfaction points (p = 0.116);
   leave-one-cohort-out estimates remain positive, but the macro-control
   sensitivity is much smaller.
4. **The mechanism evidence is insufficient.** The SDG 9 response is near zero
   and imprecise, while productive capacity has a positive but statistically
   uncertain response and a borderline joint pretrend test.
5. **Submission decision.** Keep the principal manuscript associational and
   use this notebook as a transparent feasibility audit. A causal extension
   requires exact enactment dates, implementation evidence, and verification
   of overlapping reforms for the treated countries.
"""
    ),
]

nbf.write(notebook, NOTEBOOK_PATH)


def execute_in_process(notebook_node):
    namespace = {"__name__": "__main__"}
    execution_count = 0
    original_show = plt.show
    try:
        for cell in notebook_node["cells"]:
            if cell["cell_type"] != "code":
                continue
            execution_count += 1
            cell["execution_count"] = execution_count
            outputs = []
            stdout = io.StringIO()
            captured_images: list[str] = []

            def capture_show(*args, **kwargs):
                buffer = io.BytesIO()
                plt.gcf().savefig(buffer, format="png", dpi=144, bbox_inches="tight")
                captured_images.append(base64.b64encode(buffer.getvalue()).decode())
                plt.close(plt.gcf())

            plt.show = capture_show
            syntax_tree = ast.parse(cell["source"], mode="exec")
            trailing_expression = None
            if syntax_tree.body and isinstance(syntax_tree.body[-1], ast.Expr):
                trailing_expression = ast.Expression(syntax_tree.body.pop().value)
            with contextlib.redirect_stdout(stdout):
                exec(
                    compile(syntax_tree, f"<cell-{execution_count}>", "exec"),
                    namespace,
                )
                result = (
                    eval(
                        compile(
                            trailing_expression,
                            f"<cell-{execution_count}>",
                            "eval",
                        ),
                        namespace,
                    )
                    if trailing_expression is not None
                    else None
                )
            if stdout.getvalue():
                outputs.append(
                    nbf.v4.new_output(
                        "stream",
                        name="stdout",
                        text=stdout.getvalue(),
                    )
                )
            if result is not None:
                data = {"text/plain": repr(result)}
                if hasattr(result, "to_html"):
                    data["text/html"] = result.to_html()
                outputs.append(
                    nbf.v4.new_output(
                        "execute_result",
                        data=data,
                        execution_count=execution_count,
                        metadata={},
                    )
                )
            for image_data in captured_images:
                outputs.append(
                    nbf.v4.new_output(
                        "display_data",
                        data={"image/png": image_data},
                        metadata={},
                    )
                )
            cell["outputs"] = outputs
    finally:
        plt.show = original_show
    notebook_node["metadata"]["execution"] = {
        "status": "executed",
        "engine": "in-process deterministic runner",
    }
    return notebook_node


executed = execute_in_process(notebook)
nbf.write(executed, NOTEBOOK_PATH)
print(f"Executed notebook written to {NOTEBOOK_PATH}")
