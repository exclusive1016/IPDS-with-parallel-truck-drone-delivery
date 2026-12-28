#!/usr/bin/env python3
"""Summarise the completed P3/P4 experiments into manuscript-ready Excel tables.

Python 3.11+
Install: pip install pandas numpy scipy openpyxl
Run:     python summarize_results.py --input Results --output experiment_summary.xlsx

--input accepts folders and/or individual CSV and Excel (.xlsx/.xlsm) files.
The input files should be the result files exported by the MIP experiment runner.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


# Experimental design. Change these settings only if the actual design changes.
SCALES = (20, 50, 100, 200)
DISTRIBUTIONS = ("Uniform", "Right-skewed", "Left-skewed")
CAPACITIES = (0.25, 0.35, 0.45)
SPEED_RATIOS = (1.5, 2.0, 3.0)
REPLICATIONS = 10
TIME_DISTRIBUTION = "Uniform"
TIME_CAPACITY = 0.35
TIME_SPEED_RATIO = 2.0
PROBLEMS = ("P3", "P4")
LEVELS = ("Low", "Middle", "High")
TIE_TOL = 1e-7
INTEGER_TOL = 1e-3

ALGORITHMS = {
    "Truck": "Truck-Only",
    "MaxDrone": "Max-Drone",
    "SPT_OS": "SPT+OS",
    "Ratio_OS": "Ratio+OS",
    "Proposed": "FFD+OS",
}
P3_ALGORITHMS = ("Truck", "MaxDrone", "Proposed")
P4_ALGORITHMS = tuple(ALGORITHMS)
KEY_COLUMNS = [
    "Problem", "Testbed", "n", "Distribution", "W_d", "v", "Instance_ID",
    "Time_Level", "Remark", "Perturbation",
]
REQUIRED_COLUMNS = [
    "Problem", "Testbed", "n", "Distribution", "W_d", "v", "Instance_ID",
    "Status", "T_d", "T_t", "Algorithm", "n_eligible", "p_min",
    "Mksp_Truck", "Mksp_MaxDrone", "Mksp_Proposed", "Obj_Gurobi",
    "LB_Gurobi", "LB_Theo", "LB_Cap", "MIP_Gap(%)", "Time(s)",
    "Eligible(%)", "CPU_Proposed(s)",
]
RAW_SIGNATURE = {"Problem", "Testbed", "Instance_ID", "Mksp_Proposed"}


def algorithms_for(problem: str) -> tuple[str, ...]:
    return P3_ALGORITHMS if problem == "P3" else P4_ALGORITHMS


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", nargs="+", default=["Results"],
        help="Result files or folders (default: Results).",
    )
    parser.add_argument(
        "--output", default="experiment_summary.xlsx",
        help="Output Excel workbook.",
    )
    parser.add_argument(
        "--include-heuristic-only", action="store_true",
        help="Include heuristic-only pre-experiments. Missing solver metrics stay blank.",
    )
    return parser.parse_args()


def input_paths(items: list[str], output: Path) -> list[Path]:
    files = set()
    for item in items:
        path = Path(item).expanduser()
        if not path.exists():
            raise ValueError(f"Input does not exist: {path}")
        candidates = path.rglob("*") if path.is_dir() else [path]
        files.update(
            candidate.resolve() for candidate in candidates
            if candidate.is_file()
            and candidate.suffix.lower() in {".csv", ".xlsx", ".xlsm"}
            and not candidate.name.startswith("~$")
            and candidate.resolve() != output.resolve()
        )
    return sorted(files)


def read_inputs(paths: list[Path], include_heuristic: bool, notes: list[str]):
    frames, sources = [], []
    for path in paths:
        if path.suffix.lower() == ".csv":
            sheets = {"CSV": pd.read_csv(path)}
        else:
            sheets = pd.read_excel(path, sheet_name=None, engine="openpyxl")
        for sheet, raw in sheets.items():
            raw.columns = raw.columns.astype(str).str.strip()
            if not RAW_SIGNATURE <= set(raw.columns):
                continue
            missing = set(REQUIRED_COLUMNS) - set(raw.columns)
            if missing:
                raise ValueError(f"{path.name} / {sheet}: missing columns {sorted(missing)}")
            raw = raw.dropna(subset=["Instance_ID"]).copy()
            if not include_heuristic:
                raw = raw[raw["Status"].astype(str).str.upper() != "HEURISTIC_ONLY"].copy()
            if raw.empty:
                continue
            raw["_Source"] = f"{path} / {sheet}"
            frames.append(raw)
            sources.append((str(path), sheet, len(raw)))
    if not frames:
        raise ValueError("No completed raw result rows found. Check --input and the result files.")
    if not include_heuristic:
        notes.append("Rows marked HEURISTIC_ONLY are excluded.")
    else:
        notes.append("HEURISTIC_ONLY rows may be included; missing solver metrics are blank.")
    return pd.concat(frames, ignore_index=True, sort=False), sources


def prepare_data(data: pd.DataFrame, notes: list[str]) -> pd.DataFrame:
    data = data.copy()
    data["Problem"] = data["Problem"].astype(str).str.strip().str.upper()
    data["Testbed"] = data["Testbed"].astype(str).str.strip().str.replace(" ", "_").str.lower()
    data["Distribution"] = data["Distribution"].astype(str).str.strip()
    if not set(data["Problem"]) <= set(PROBLEMS):
        raise ValueError("Unexpected problem label. Expected P3 or P4.")
    if not set(data["Testbed"]) <= {"base", "correlated", "time_ratio", "perturbed"}:
        raise ValueError("Unexpected testbed label.")
    if ((data["Problem"] != "P4") & data["Testbed"].isin(["correlated", "perturbed"])).any():
        raise ValueError("The correlated and perturbed testbeds are designed for P4.")

    for col in ("Time_Level", "Remark", "Perturbation", "Instance_Key"):
        if col not in data:
            data[col] = np.nan
    data["Time_Level"] = (
        data["Time_Level"].fillna("").astype(str).str.strip().str.title()
        .replace({"Medium": "Middle", "Normal": "Middle"})
    )
    # This field is relevant only to the separate time-ratio experiments.
    data.loc[data["Testbed"] != "time_ratio", "Time_Level"] = ""
    numerical = [
        "n", "W_d", "v", "Instance_ID", "Remark", "Perturbation",
        "T_d", "T_t", "n_eligible", "p_min", "Obj_Gurobi", "LB_Gurobi",
        "LB_Theo", "LB_Cap", "LB_Best", "MIP_Gap(%)", "Time(s)", "Eligible(%)",
    ]
    for key in ALGORITHMS:
        numerical.extend([
            f"Mksp_{key}", f"CPU_{key}(s)", f"TB_{key}",
            f"TLU_{key}(%)", f"DAR_{key}(%)", f"Gap_{key}(%)",
        ])
    for col in numerical:
        if col not in data:
            data[col] = np.nan
        data[col] = pd.to_numeric(data[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

    for col in ("n", "Instance_ID", "W_d", "v", "T_d", "T_t", "n_eligible"):
        if data[col].isna().any():
            raise ValueError(f"Missing or nonnumeric value in {col}.")
    for col in ("n", "Instance_ID", "n_eligible"):
        if not (data[col] == data[col].round()).all():
            raise ValueError(f"Expected integer values in {col}.")
        data[col] = data[col].astype(int)
    if (data[["n", "W_d", "v", "T_d", "T_t"]] <= 0).any().any():
        raise ValueError("A required instance parameter is nonpositive.")
    if ((data["n_eligible"] < 0) | (data["n_eligible"] > data["n"])).any():
        raise ValueError("n_eligible is outside [0, n].")
    if data.loc[data["n_eligible"] > 0, "p_min"].isna().any():
        raise ValueError("p_min is missing for an instance with drone-eligible jobs.")

    # Use the actual travel time to identify the P3 time level.
    ratio_p3 = (data["Testbed"] == "time_ratio") & (data["Problem"] == "P3")
    p3_levels = {15: "Low", 30: "Middle", 45: "High"}
    data.loc[ratio_p3, "Time_Level"] = data.loc[ratio_p3, "T_d"].map(p3_levels)
    if not data.loc[data["Testbed"] == "time_ratio", "Time_Level"].isin(LEVELS).all():
        raise ValueError("Unexpected time-ratio level; check the final experimental design.")
    perturbed = data["Testbed"] == "perturbed"
    if data.loc[perturbed, ["Remark", "Perturbation"]].isna().any().any():
        raise ValueError("Remark or Perturbation is missing for a perturbed instance.")

    # Protect against accidental inclusion of a different run or an old dataset.
    # Identical rows exported as both CSV and Excel are counted only once.
    repeated = data.duplicated(KEY_COLUMNS, keep=False)
    if repeated.any():
        numeric_compare = [c for c in numerical if c not in KEY_COLUMNS]
        string_compare = ["Algorithm", "Instance_Key"]
        for _, group in data[repeated].groupby(KEY_COLUMNS, dropna=False, sort=False):
            values = group[numeric_compare].to_numpy(float)
            same_numbers = np.allclose(values, values[0], rtol=1e-10, atol=1e-9, equal_nan=True)
            same_labels = (group[string_compare].fillna("").nunique() <= 1).all()
            if not (same_numbers and same_labels):
                raise ValueError(
                    "Conflicting duplicate instance. Keep only the intended run: "
                    + str(group[KEY_COLUMNS + ["_Source"]].to_dict("records"))
                )
        before = len(data)
        data = data.drop_duplicates(KEY_COLUMNS).copy()
        notes.append(f"Removed {before - len(data)} identical duplicate input rows.")

    for problem in PROBLEMS:
        selected = data["Problem"] == problem
        for key in algorithms_for(problem):
            makespan = data.loc[selected, f"Mksp_{key}"]
            if makespan.isna().any() or (makespan <= 0).any():
                raise ValueError(f"{problem}: missing or invalid makespan for {ALGORITHMS[key]}.")

    base = data[data["Testbed"] == "base"]
    for col, expected in (
        ("n", SCALES), ("Distribution", DISTRIBUTIONS),
        ("W_d", CAPACITIES), ("v", SPEED_RATIOS),
    ):
        if not base[col].isin(expected).all():
            raise ValueError(f"Unexpected Base {col}; check design constants and input versions.")
    if (base.loc[base["n_eligible"] > 0, "p_min"] >= base.loc[base["n_eligible"] > 0, "T_d"]).any():
        notes.append("Base contains a nontrivial p_min >= T_d instance; check time settings and the proposed algorithm label.")
    if not np.allclose(base.loc[base["Problem"] == "P3", "T_d"], 30, atol=TIE_TOL, rtol=0):
        raise ValueError("The selected P3 Base design requires T_d = 30.")

    # Check columns used by the resource allocation and CPU summaries.
    p3_base = data[(data["Problem"] == "P3") & (data["Testbed"] == "base")]
    for key in P3_ALGORITHMS:
        if p3_base[f"TB_{key}"].isna().any():
            raise ValueError(f"P3 Base: missing number of truck batches for {ALGORITHMS[key]}.")
        with_truck = p3_base[f"TB_{key}"] > 0
        if p3_base.loc[with_truck, f"TLU_{key}(%)"].isna().any():
            raise ValueError(f"P3 Base: missing truck-load utilization for {ALGORITHMS[key]}.")
    if p3_base.loc[p3_base["n_eligible"] > 0, "DAR_Proposed(%)"].isna().any():
        raise ValueError("P3 Base: missing DAR for the proposed algorithm.")
    if p3_base["Eligible(%)"].isna().any():
        raise ValueError("P3 Base: missing eligibility rates.")
    if data["CPU_Proposed(s)"].isna().any():
        raise ValueError("Missing CPU time for the proposed algorithm.")
    if data[["LB_Theo", "LB_Cap"]].isna().any().any():
        raise ValueError("Missing theoretical or capacity-based lower bound.")
    if data["MIP_Gap(%)"].isna().any():
        notes.append(f"Missing Gurobi gap on {int(data['MIP_Gap(%)'].isna().sum())} rows; excluded from its average.")
    if "MIP_Warning" in data and data["MIP_Warning"].fillna("").astype(str).str.strip().ne("").any():
        notes.append("Some input rows contain MIP_Warning; inspect the original solver results.")

    # Recompute a common lower bound and the best feasible objective.
    data["_LB"] = data[["LB_Gurobi", "LB_Theo", "LB_Cap"]].max(axis=1)
    if data["_LB"].isna().any() or (data["_LB"] <= 0).any():
        raise ValueError("A valid positive lower bound is missing.")
    has_saved_lb = data["LB_Best"].notna()
    if not np.allclose(
        data.loc[has_saved_lb, "LB_Best"], data.loc[has_saved_lb, "_LB"],
        rtol=1e-8, atol=TIE_TOL,
    ):
        notes.append("Saved LB_Best differs on some rows; recomputed max of the three lower bounds.")

    # Base, correlated and time-ratio instances use integer processing times.
    # Round only a near-integer Gurobi objective on an integer-time instance.
    # The perturbed examples have fractional processing times: do not round them.
    integer_time = (
        (data["Testbed"] != "perturbed")
        & np.isclose(data["T_d"], data["T_d"].round(), rtol=0, atol=TIE_TOL)
        & np.isclose(data["T_t"], data["T_t"].round(), rtol=0, atol=TIE_TOL)
        & np.isclose(data["Mksp_Proposed"], data["Mksp_Proposed"].round(), rtol=0, atol=TIE_TOL)
    )
    gurobi = data["Obj_Gurobi"].copy()
    roundable = integer_time & ((gurobi - gurobi.round()).abs() <= INTEGER_TOL)
    gurobi.loc[roundable] = gurobi.loc[roundable].round()
    notes.append(f"Near-integer solver objectives normalized: {int(roundable.sum())}.")
    unusual = integer_time & gurobi.notna() & ~roundable
    if unusual.any():
        notes.append(f"Check {int(unusual.sum())} non-integer solver objectives in integer-time tests.")

    data["_UB"] = gurobi
    data["_Best_heuristic"] = np.nan
    for key in ALGORITHMS:
        expected = data["Problem"].eq("P4") | (key in P3_ALGORITHMS)
        data["_UB"] = pd.concat(
            [data["_UB"], data[f"Mksp_{key}"].where(expected)], axis=1
        ).min(axis=1)
        data["_Best_heuristic"] = pd.concat(
            [data["_Best_heuristic"], data[f"Mksp_{key}"].where(expected)], axis=1
        ).min(axis=1)
    bound_error = data["_LB"] - data["_UB"]
    bound_tolerance = np.maximum(1e-6, TIE_TOL * data["_UB"])
    if (bound_error > bound_tolerance).any():
        rows = data.loc[bound_error > bound_tolerance, KEY_COLUMNS + ["_LB", "_UB", "_Source"]]
        raise ValueError("Lower bound exceeds best feasible objective; inspect:\n" + rows.to_string(index=False))
    tiny_error = (bound_error > 0).sum()
    if tiny_error:
        notes.append(f"{tiny_error} negligible LB/UB numerical discrepancies; negative displayed Dev is set to 0.")

    for key in ALGORITHMS:
        dmax = data[f"Mksp_{key}"]
        data[f"_Dev_{key}"] = (100 * (dmax - data["_LB"]) / data["_LB"]).clip(lower=0)
        data[f"_DevUB_{key}"] = (100 * (dmax - data["_UB"]) / data["_UB"]).clip(lower=0)
        data[f"_Best_{key}"] = np.isclose(dmax, data["_Best_heuristic"], rtol=0, atol=TIE_TOL)
        available = data[f"Gap_{key}(%)"].notna()
        if available.any() and not np.allclose(
            data.loc[available, f"Gap_{key}(%)"],
            data.loc[available, f"_Dev_{key}"], rtol=1e-7, atol=1e-6,
        ):
            notes.append(f"Saved Gap_{key} differs from recomputed Dev; the recomputed values are used.")

    data["_Matched"] = np.isclose(data["Mksp_Proposed"], data["_UB"], rtol=0, atol=TIE_TOL)
    data.loc[data["n_eligible"] == 0, "DAR_Proposed(%)"] = np.nan

    # The displayed order follows the manuscript.
    ranks = {name: index for index, name in enumerate(DISTRIBUTIONS)}
    data["_Distribution_order"] = data["Distribution"].map(ranks).fillna(len(ranks))
    return data.sort_values(
        ["Problem", "n", "_Distribution_order", "W_d", "v", "Instance_ID"],
        kind="stable",
    ).reset_index(drop=True)


def grouped(frame: pd.DataFrame, columns: list[str]):
    for key, group in frame.groupby(columns, dropna=False, sort=False):
        if not isinstance(key, tuple):
            key = (key,)
        yield dict(zip(columns, key)), group


def performance(frame, group_columns, keys, overall=False):
    metric_columns = [
        f"{ALGORITHMS[key]} | {metric}"
        for key in keys for metric in ("Avg", "Max", "Best")
    ]
    rows = []

    def add_row(labels, group):
        row = dict(labels, N=len(group))
        row["Gurobi | Gap"] = group["MIP_Gap(%)"].mean()
        for key in keys:
            name = ALGORITHMS[key]
            dev = group[f"_Dev_{key}"]
            row[f"{name} | Avg"] = dev.mean()
            row[f"{name} | Max"] = dev.max()
            row[f"{name} | Best"] = int(group[f"_Best_{key}"].sum())
        rows.append(row)

    for labels, group in grouped(frame, group_columns):
        add_row(labels, group)
    if overall and not frame.empty:
        add_row({group_columns[0]: "Overall"}, frame)
    return pd.DataFrame(
        rows, columns=group_columns + ["N", "Gurobi | Gap"] + metric_columns,
    )


def resource_table(frame):
    group_columns = ["Distribution", "W_d", "v"]
    fields = {
        "Eli. (%)": "Eligible(%)",
        "Truck-Only | TB": "TB_Truck",
        "Truck-Only | TLU": "TLU_Truck(%)",
        "Max-Drone | TB": "TB_MaxDrone",
        "Max-Drone | TLU": "TLU_MaxDrone(%)",
        "FFD+OS | DAR": "DAR_Proposed(%)",
        "FFD+OS | TB": "TB_Proposed",
        "FFD+OS | TLU": "TLU_Proposed(%)",
    }
    rows = []

    def add_row(labels, group):
        row = dict(labels, N=len(group))
        row.update({label: group[column].mean() for label, column in fields.items()})
        rows.append(row)

    for labels, group in grouped(frame, group_columns):
        add_row(labels, group)
    if not frame.empty:
        add_row({"Distribution": "Overall"}, frame)
    return pd.DataFrame(rows, columns=group_columns + ["N"] + list(fields))


def best_known_table(base):
    rows = []
    for labels, group in grouped(base, ["Problem", "n"]):
        rows.append(dict(
            labels, N=len(group), Matched=int(group["_Matched"].sum()),
            **{
                "Avg DevUB (%)": group["_DevUB_Proposed"].mean(),
                "Max DevUB (%)": group["_DevUB_Proposed"].max(),
                "CPU (s)": group["CPU_Proposed(s)"].mean(),
            },
        ))
    return pd.DataFrame(rows, columns=[
        "Problem", "n", "N", "Avg DevUB (%)", "Max DevUB (%)", "Matched", "CPU (s)",
    ])


def holm_adjust(pvalues):
    """Holm step-down adjustment, preserving the original comparison order."""
    values = np.asarray(pvalues, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty(len(values))
    running_max = 0.0
    for rank, index in enumerate(order):
        running_max = max(running_max, (len(values) - rank) * values[index])
        adjusted[index] = min(1.0, running_max)
    return adjusted


def pairwise_table(base, notes):
    rows = []
    full_block_size = len(CAPACITIES) * len(SPEED_RATIOS)
    for problem in PROBLEMS:
        frame = base[base["Problem"] == problem]
        if frame.empty:
            continue
        tested_rows, pvalues = [], []
        for key in algorithms_for(problem):
            if key == "Proposed":
                continue
            diff = frame[f"Mksp_{key}"] - frame["Mksp_Proposed"]
            win = int((diff > TIE_TOL).sum())
            loss = int((diff < -TIE_TOL).sum())
            tie = len(diff) - win - loss
            imp = 100 * diff / frame[f"Mksp_{key}"]
            row = {
                "Problem": problem, "Baseline": ALGORITHMS[key], "N": len(frame),
                "Win / Tie / Loss": f"{win} / {tie} / {loss}",
                "Avg. Imp. (%)": imp.mean(),
                "Raw p-value": np.nan, "Holm p-value": np.nan, "Paired blocks": np.nan,
            }
            # Each generated job set is reused for the 9 W_d/v combinations.
            # Average the paired differences within each complete job set.
            block = frame.assign(_Diff=diff).groupby(
                ["n", "Distribution", "Instance_ID"], sort=False
            )["_Diff"].agg(["size", "mean"])
            paired = block.loc[block["size"] == full_block_size, "mean"].to_numpy()
            paired[np.abs(paired) <= TIE_TOL] = 0
            row["Paired blocks"] = len(paired)
            if len(paired):
                pvalue = 1.0 if np.all(paired == 0) else float(wilcoxon(
                    paired, alternative="two-sided", zero_method="wilcox"
                ).pvalue)
                row["Raw p-value"] = pvalue
                tested_rows.append(row)
                pvalues.append(pvalue)
            if len(paired) < len(block) and key == "Truck":
                notes.append(f"{problem} Wilcoxon: excluded {len(block) - len(paired)} incomplete job-set blocks.")
            rows.append(row)
        if pvalues:
            for row, corrected in zip(tested_rows, holm_adjust(pvalues)):
                row["Holm p-value"] = corrected
    return pd.DataFrame(rows, columns=[
        "Problem", "Baseline", "N", "Win / Tie / Loss", "Avg. Imp. (%)",
        "Holm p-value", "Raw p-value", "Paired blocks",
    ])


def figure_table(frame, column):
    rows = []
    columns = [column, "N"] + [
        f"{ALGORITHMS[key]} | {metric}"
        for key in P4_ALGORITHMS for metric in ("Avg", "Max")
    ]
    for labels, group in grouped(frame, [column]):
        row = dict(labels, N=len(group))
        for key in P4_ALGORITHMS:
            row[f"{ALGORITHMS[key]} | Avg"] = group[f"_Dev_{key}"].mean()
            row[f"{ALGORITHMS[key]} | Max"] = group[f"_Dev_{key}"].max()
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def time_ratio_data(data, notes):
    fixed = (
        data["Distribution"].eq(TIME_DISTRIBUTION)
        & np.isclose(data["W_d"], TIME_CAPACITY, rtol=0, atol=TIE_TOL)
        & np.isclose(data["v"], TIME_SPEED_RATIO, rtol=0, atol=TIE_TOL)
    )
    middle = data[(data["Testbed"] == "base") & fixed].copy()
    middle["Time_Level"] = "Middle"
    extra = data[(data["Testbed"] == "time_ratio") & fixed].copy()
    if not np.allclose(extra["T_t"], extra["v"] * extra["T_d"], rtol=0, atol=TIE_TOL):
        raise ValueError("Time-ratio instances must satisfy T_t = v * T_d.")
    excluded = int(((data["Testbed"] == "time_ratio") & ~fixed).sum())
    if excluded:
        notes.append(f"Excluded {excluded} time-ratio rows outside the fixed W_d/v/distribution setting.")

    # Middle is obtained from the main experiments. If also present in a
    # dedicated file, check the travel times and reuse the main-experiment row.
    match = ["Problem", "n", "Instance_ID"]
    lookup = middle.set_index(match)[["T_d", "T_t"]]
    keep = []
    for index, row in extra.iterrows():
        lookup_key = tuple(row[col] for col in match)
        level = row["Time_Level"]
        if row["Problem"] == "P4" and level == "Low" and row["n_eligible"] > 0:
            if not np.isclose(row["T_d"], row["p_min"], rtol=0, atol=TIE_TOL):
                raise ValueError(f"Invalid P4 low time level: {lookup_key}")
        if lookup_key in lookup.index:
            base_row = lookup.loc[lookup_key]
            if level == "Middle":
                if not np.isclose(row["T_d"], base_row["T_d"], rtol=0, atol=TIE_TOL):
                    raise ValueError(f"Time-ratio middle level differs from Base: {lookup_key}")
                continue
            if level == "High" and not np.isclose(
                row["T_d"], 1.5 * base_row["T_d"], rtol=0, atol=TIE_TOL,
            ):
                raise ValueError(f"High time level differs from the final design: {lookup_key}")
        keep.append(index)
    return pd.concat([middle, extra.loc[keep]], ignore_index=True)


def time_ratio_table(frame, by_scale=False):
    rows = []
    for problem in PROBLEMS:
        for level in LEVELS:
            for n in SCALES if by_scale else [None]:
                group = frame[(frame["Problem"] == problem) & (frame["Time_Level"] == level)]
                if by_scale:
                    group = group[group["n"] == n]
                td_labels = {
                    "P3": ("15", "30", "45"),
                    "P4": ("p_min", "2 ceil(p_avg)", "3 ceil(p_avg)"),
                }
                row = {
                    "Problem": problem, "n": n, "T_d": td_labels[problem][LEVELS.index(level)],
                    "Proposed algorithm": "FFD+Drone Last" if level == "Low" else "FFD+OS",
                    "N": len(group), "Gurobi | Gap": group["MIP_Gap(%)"].mean(),
                }
                for key in P4_ALGORITHMS:
                    name = "Proposed" if key == "Proposed" else ALGORITHMS[key]
                    applicable = key in algorithms_for(problem)
                    dev = group[f"_Dev_{key}"] if applicable else pd.Series(dtype=float)
                    row[f"{name} | Avg"] = dev.mean()
                    row[f"{name} | Max"] = dev.max()
                    # Count per-instance best makespans among applicable heuristics,
                    # including ties; preserve missing/inapplicable groups as blank.
                    row[f"{name} | Best"] = (
                        int(group[f"_Best_{key}"].sum()) if applicable and not group.empty else np.nan
                    )
                rows.append(row)
    columns = ["Problem"] + (["n"] if by_scale else []) + [
        "T_d", "Proposed algorithm", "N", "Gurobi | Gap",
    ] + [
        f"{'Proposed' if key == 'Proposed' else ALGORITHMS[key]} | {metric}"
        for key in P4_ALGORITHMS for metric in ("Avg", "Max", "Best")
    ]
    return pd.DataFrame(rows, columns=columns)


def perturbed_table(data):
    rows = []
    frame = data[data["Testbed"] == "perturbed"].sort_values(["Remark", "n", "Perturbation"])
    for labels, group in grouped(frame, ["Remark", "n", "Perturbation"]):
        rows.append(dict(
            labels, N=len(group),
            Algorithm=" / ".join(sorted(group["Algorithm"].dropna().unique())),
            **{
                "Gurobi Gap (%)": group["MIP_Gap(%)"].mean(),
                "Avg Dev (%)": group["_Dev_Proposed"].mean(),
                "Max Dev (%)": group["_Dev_Proposed"].max(),
                "Avg DevUB (%)": group["_DevUB_Proposed"].mean(),
            },
        ))
    return pd.DataFrame(rows, columns=[
        "Remark", "n", "Perturbation", "Algorithm", "N", "Gurobi Gap (%)",
        "Avg Dev (%)", "Max Dev (%)", "Avg DevUB (%)",
    ])


def cpu_table(base):
    rows = []
    columns = ["Problem", "n", "N", "Gurobi time (s)"] + [
        f"{name} CPU (s)" for name in ALGORITHMS.values()
    ]
    for labels, group in grouped(base, ["Problem", "n"]):
        row = dict(labels, N=len(group))
        row["Gurobi time (s)"] = group["Time(s)"].mean()
        for key, name in ALGORITHMS.items():
            row[f"{name} CPU (s)"] = group[f"CPU_{key}(s)"].mean()
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def run_info(data, time_data, sources, notes):
    rows = []
    per_scale = REPLICATIONS * len(DISTRIBUTIONS) * len(CAPACITIES) * len(SPEED_RATIOS)

    def add(label, observed, expected, detail=""):
        rows.append({
            "Item": label, "Observed": observed, "Expected": expected,
            "Check": "Complete" if observed == expected else "Check count",
            "Detail": detail,
        })

    for problem in PROBLEMS:
        for n in SCALES:
            group = data[
                (data["Testbed"] == "base") & (data["Problem"] == problem) & (data["n"] == n)
            ]
            add(f"{problem} Base n={n}", len(group), per_scale)
            for dist in DISTRIBUTIONS:
                for wd in CAPACITIES:
                    for v in SPEED_RATIOS:
                        count = len(group[
                            group["Distribution"].eq(dist) & group["W_d"].eq(wd) & group["v"].eq(v)
                        ])
                        if count != REPLICATIONS and not group.empty:
                            add(f"{problem} n={n}: {dist}, W_d={wd}, v={v}", count, REPLICATIONS)
        for level in LEVELS:
            for n in SCALES:
                count = len(time_data[
                    (time_data["Problem"] == problem) & (time_data["Time_Level"] == level)
                    & (time_data["n"] == n)
                ])
                add(f"{problem} time ratio {level}, n={n}", count, REPLICATIONS)
    for n in SCALES:
        count = len(data[(data["Testbed"] == "correlated") & (data["Problem"] == "P4") & (data["n"] == n)])
        add(f"P4 Correlated n={n}", count, REPLICATIONS)
    for remark in (1, 3):
        for delta in (0.05, 0.1):
            count = len(data[(data["Testbed"] == "perturbed") & (data["Remark"] == remark) & (data["Perturbation"] == delta)])
            add(f"P4 Perturbed Remark {remark}, delta={delta}", count, REPLICATIONS)
    for path, sheet, count in sources:
        rows.append({"Item": "Input source", "Observed": count, "Detail": f"{path} / {sheet}"})
    for note in notes:
        rows.append({"Item": "Note", "Detail": note})
    return pd.DataFrame(rows, columns=["Item", "Observed", "Expected", "Check", "Detail"])


def excel_value(value):
    if pd.isna(value):
        return None
    return value.item() if isinstance(value, np.generic) else value


def number_format(column):
    leaf = column.split(" | ")[-1]
    if "p-value" in column:
        return "0.00E+00"
    if leaf in {"n", "N", "Best", "Matched", "Remark", "Paired blocks", "Observed", "Expected"}:
        return "0"
    if "CPU" in column:
        return "0.0000"
    if "DevUB" in column:
        return "0.000"
    if leaf == "v":
        return "0.0"
    return "0.00"


def write_sheet(workbook, name, title, frame, note="", highlight=False):
    """Write two-level manuscript headings, numeric cells and readable widths."""
    sheet = workbook.create_sheet(name)
    columns = list(frame.columns)
    last = len(columns)
    sheet.merge_cells(start_row=1, start_column=1, end_row=1, end_column=last)
    sheet.cell(1, 1, title).font = Font(name="Calibri", size=14, bold=True, color="24364B")
    sheet.row_dimensions[1].height = 23
    sheet.merge_cells(start_row=2, start_column=1, end_row=2, end_column=last)
    cell = sheet.cell(2, 1, note if not frame.empty else "No matching completed data loaded. " + note)
    cell.font = Font(name="Calibri", size=9, italic=True, color="52606D")
    cell.alignment = Alignment(wrap_text=True, vertical="center")
    sheet.row_dimensions[2].height = 30

    header_fill = PatternFill("solid", fgColor="E8EDF3")
    edge = Side(style="thin", color="B7C3CF")
    # Group consecutive algorithm metrics under a shared first header.
    index = 0
    while index < last:
        column = columns[index]
        if " | " not in column:
            sheet.merge_cells(start_row=4, start_column=index + 1, end_row=5, end_column=index + 1)
            sheet.cell(4, index + 1, column)
            index += 1
            continue
        parent = column.split(" | ")[0]
        end = index + 1
        while end < last and columns[end].startswith(parent + " | "):
            end += 1
        if end - index > 1:
            sheet.merge_cells(start_row=4, start_column=index + 1, end_row=4, end_column=end)
        sheet.cell(4, index + 1, parent)
        for j in range(index, end):
            sheet.cell(5, j + 1, columns[j].split(" | ")[1])
        index = end

    for row in sheet.iter_rows(min_row=4, max_row=5, min_col=1, max_col=last):
        for c in row:
            c.fill = header_fill
            c.font = Font(name="Calibri", size=10, bold=True, color="24364B")
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            c.border = Border(bottom=edge)
    sheet.row_dimensions[4].height = 25
    sheet.row_dimensions[5].height = 20

    best_columns = {
        metric: [j for j, col in enumerate(columns) if col.endswith(" | " + metric)]
        for metric in ("Avg", "Max", "Best")
    }
    for i, record in enumerate(frame.itertuples(index=False, name=None), start=6):
        overall = any(isinstance(value, str) and value == "Overall" for value in record)
        bold_indices = set()
        if highlight:
            for metric, indices in best_columns.items():
                values = [(j, record[j]) for j in indices if pd.notna(record[j])]
                if len(values) >= 2:
                    # Bold ties at the displayed two-decimal precision.
                    target = (max if metric == "Best" else min)(round(float(value), 2) for _, value in values)
                    bold_indices.update(j for j, value in values if round(float(value), 2) == target)
        for j, value in enumerate(record):
            c = sheet.cell(i, j + 1, excel_value(value))
            c.font = Font(name="Calibri", size=10, bold=overall or j in bold_indices)
            if isinstance(c.value, (int, float)):
                c.number_format = number_format(columns[j])
                c.alignment = Alignment(horizontal="right", vertical="center")
            else:
                c.alignment = Alignment(horizontal="left", vertical="center")
            if overall:
                c.border = Border(top=edge)
                c.fill = PatternFill("solid", fgColor="F0F3F6")

    for j, column in enumerate(columns, start=1):
        values = frame[column].dropna()
        text_width = max((len(str(v)) for v in values if isinstance(v, str)), default=0)
        width = max(9, len(column.split(" | ")[-1]) + 3, min(42, text_width + 3))
        if column == "Detail":
            width = 85
        if column == "Item":
            width = 53
        sheet.column_dimensions[get_column_letter(j)].width = width
    sheet.freeze_panes = "B6"
    sheet.sheet_view.showGridLines = False
    sheet.print_title_rows = "4:5"
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.fitToWidth = 1
    sheet.page_setup.fitToHeight = 0


def build_workbook(data, sources, notes, output):
    base = data[data["Testbed"] == "base"]
    p3 = base[base["Problem"] == "P3"]
    p4 = base[base["Problem"] == "P4"]
    ratio = time_ratio_data(data, notes)
    correlated = data[(data["Testbed"] == "correlated") & (data["Problem"] == "P4")]
    if not correlated.empty and len(correlated[["W_d", "v"]].drop_duplicates()) > 1:
        notes.append("Correlated inputs contain more than one W_d/v setting; verify before pooling them.")
    wb = Workbook()
    wb.remove(wb.active)

    performance_note = "All deviations and Gurobi gaps in %. Best includes ties among heuristics. N is the number of instances."
    write_sheet(wb, "P3_overall", "6.2 P3 - Overall performance",
                performance(p3, ["n", "Distribution"], P3_ALGORITHMS, overall=True),
                performance_note, highlight=True)
    write_sheet(wb, "P3_resource", "6.2 P3 - Average resource allocation",
                resource_table(p3),
                "Eli., TLU and DAR in %. TB is the number of truck batches. DAR excludes instances with no eligible jobs.")
    write_sheet(wb, "P4_overall", "6.3 P4 - Overall performance",
                performance(p4, ["n", "Distribution"], P4_ALGORITHMS, overall=True),
                performance_note, highlight=True)
    write_sheet(wb, "Best_known_CPU", "P3/P4 - Best known feasible solutions and CPU time",
                best_known_table(base),
                "DevUB in %. UB is the best known feasible makespan across Gurobi and the tested heuristics. Matched counts equal makespans.")
    write_sheet(wb, "Pairwise_tests", "P3/P4 - Pairwise performance comparisons",
                pairwise_table(base, notes),
                "Win/Tie/Loss and mean relative improvement per instance. P3 and P4: two-sided Wilcoxon on complete paired job-set blocks; Holm adjustment performed separately within each problem.")
    for label, column in (("Distribution", "Distribution"), ("Wd", "W_d"), ("v", "v")):
        write_sheet(wb, f"Fig3_{label}", f"Figure 3 - P4 sensitivity to {column}",
                    figure_table(p4, column),
                    "The Avg and Max columns provide the data for the two rows of Figure 3, across all four instance scales.", highlight=True)
    write_sheet(wb, "Correlated_P4", "6.4 P4 - Correlated job attributes",
                performance(correlated, ["n"], P4_ALGORITHMS), performance_note, highlight=True)
    write_sheet(wb, "Time_ratio", "6.5 - Production-to-transportation time ratios",
                time_ratio_table(ratio),
                f"Fixed {TIME_DISTRIBUTION}, W_d={TIME_CAPACITY}, v={TIME_SPEED_RATIO}. Middle reused from Base; N=0 denotes missing data. p_avg is the mean processing time. Avg and Max refer to deviations in %. Best counts best heuristic makespans, including ties.",
                highlight=True)
    write_sheet(wb, "Perturbed_P4", "6.6 P4 - Perturbed worst-case instances",
                perturbed_table(data),
                "Deviations in %. Fractional processing and travel times are preserved. No rounding of solver objectives.")

    # Original Supplementary Materials Tables S1-S8: one table per scale.
    table_id = 1
    for problem, frame in (("P3", p3), ("P4", p4)):
        for n in SCALES:
            write_sheet(
                wb, f"S{table_id}_{problem}_n{n}", f"Supplementary Table S{table_id} - {problem}, n={n}",
                performance(frame[frame["n"] == n], ["Distribution", "W_d", "v"],
                            algorithms_for(problem), overall=True),
                performance_note, highlight=True,
            )
            table_id += 1
    write_sheet(wb, "Time_ratio_by_n", "Additional detail - Time ratio by instance scale",
                time_ratio_table(ratio, by_scale=True),
                "Same metrics as Time_ratio, with one row per problem, time level and instance scale.", highlight=True)
    write_sheet(wb, "CPU_by_algorithm", "Additional detail - Mean CPU time by algorithm",
                cpu_table(base), "CPU time and solver wall-clock time, in seconds.")
    notes.append(f"Best and Match use absolute makespan tolerance {TIE_TOL:g}.")
    notes.append("Dev = 100 (D - LB)/LB; DevUB = 100 (D - UB)/UB; LB = max(LB_Gurobi, LB_Theo, LB_Cap).")
    notes.append("Best and pairwise comparisons use full-precision makespans, not rounded Dev values.")
    notes.append("CPU times, MIP gaps and other statistics are averaged over the available rows.")
    write_sheet(wb, "Run_info", "Input coverage and calculation notes",
                run_info(data, ratio, sources, notes),
                "Verify the observed and expected counts before copying results into the manuscript.")
    if p3.empty and not p4.empty:
        wb.active = wb.sheetnames.index("P4_overall")
    output.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output)
    return len(wb.sheetnames)


def main():
    args = arguments()
    output = Path(args.output).expanduser().resolve()
    if output.suffix.lower() != ".xlsx":
        raise ValueError("The output file must have an .xlsx extension.")
    notes = []
    raw, sources = read_inputs(input_paths(args.input, output), args.include_heuristic_only, notes)
    prepared = prepare_data(raw, notes)
    count = build_workbook(prepared, sources, notes, output)
    print(f"Processed {len(prepared)} unique result rows from {len(sources)} input sheets.")
    print(prepared.groupby(["Problem", "Testbed"]).size().to_string())
    print(f"Saved {count} worksheets: {output}")
    print("Check Run_info for missing experiments or input warnings.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
