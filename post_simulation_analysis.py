import argparse
import csv
import numpy as np
import pandas as pd
import os
from pathlib import Path
from functools import lru_cache
from itertools import product

PROJECT_DIR = Path(__file__).resolve().parent

from numpy.random._generator import default_rng
from scipy.stats import wilcoxon
from scipy import stats

# Existing model RVUs split into work, practice expense, and malpractice.
EXAM_RVU_COMPONENTS = {
    "Screen Mammo 0.76": (0.76, 2.99, 0.05),
    "Screen Mammo 0.6": (0.60, 0.91, 0.03),
    "Dx Mammo 1.68": (1.68, 3.64 + 1.79, 0.08 + 0.05),
    "Dx Mammo 0": (0.0, 0.0, 0.0),
    "Dx Mammo 1": (1.0, 3.64, 0.08),
    "Dx Mammo 0.81": (0.81, 2.86, 0.06),
    "Dx US 0.68": (0.68, 1.79, 0.05),
    "Screen US 0.73": (0.73, 2.24, 0.05),
    "Bx US 3.91": (3.91, 2.86 + 0.55, 0.06 + 0.34),
    "Bx Mammo 4.1": (4.10, 2.86 + 0.58, 0.06 + 0.35),
    "Bx MRI 4.45": (4.45, 2.86 + 0.63, 0.06 + 0.35),
    "MRI 1.6": (1.60, 4.82, 0.10),
    "MRI 1.45": (1.45, 4.88, 0.09),
    "MRI 2.3": (2.30, 7.77, 0.16),
    "MRI 2.1": (2.10, 7.80, 0.15),
}
exam_type_rvu_dict = {exam: sum(parts) for exam, parts in EXAM_RVU_COMPONENTS.items()}
MEDICARE_CONVERSION_FACTOR_2025 = 32.3465
LA_GPCI_2025 = (1.042, 1.194, 0.690)  # Work, practice expense, malpractice.
medicare_fee_by_exam = {
    exam: MEDICARE_CONVERSION_FACTOR_2025 * sum(part * gpci for part, gpci in zip(parts, LA_GPCI_2025))
    for exam, parts in EXAM_RVU_COMPONENTS.items()
}


@lru_cache(maxsize=None)
def matched_rvu_weights(site, *, medicare=False):
    mix = pd.read_csv(PROJECT_DIR / "data" / f"exam_percent_rvu_{site}.csv").set_index("exam_type_rvu")
    amounts = medicare_fee_by_exam if medicare else exam_type_rvu_dict
    values = pd.Series(amounts)
    result = {}
    for hour in range(7, 17):
        weights = mix[f"h_{hour}"]
        expected = {}
        for exam, prefix in (("screen", "Screen Mammo "), ("dx mammo", "Dx Mammo "), ("mri", "MRI ")):
            variants = values.loc[values.index.str.startswith(prefix)]
            variant_weights = weights.reindex(variants.index)
            total = variant_weights.sum()
            expected[exam] = (variants * variant_weights).sum() / total if total > 0 else variants.mean()
        expected.update({
            "dx us": amounts["Dx US 0.68"],
            "screen us": amounts["Screen US 0.73"],
            "us bx": amounts["Bx US 3.91"],
            "mammo bx": amounts["Bx Mammo 4.1"],
            "mri-guided bx": amounts["Bx MRI 4.45"],
        })
        expected["dx mammo us"] = expected["dx mammo"] + expected["dx us"]
        result[hour] = expected
    return result


def matched_rvu_components(visits, site, *, medicare=False):
    """Value moved diagnostic components at their original scheduled hour."""
    weights = matched_rvu_weights(site, medicare=medicare)
    for visit in visits.itertuples(index=False):
        hour = int(visit.arrival_ts) + 7
        exam = visit.patient_type
        if exam.startswith("screen + "):
            yield "screen", weights[hour]["screen"]
            hour = int(visit.dx_scheduled_arrival_ts) + 7
            exam = visit.dx_scheduled_patient_type
        yield exam, weights[hour][exam]


def matched_rvu(visits, site, *, medicare=False):
    return sum((value for _, value in matched_rvu_components(visits, site, medicare=medicare)), 0.0)


def get_rvu(df, site="Site_1", rng=None, *, medicare=False):  # Added rng parameter
    # Use the passed RNG object, or create a new one (though caller should manage the seed)
    if rng is None:
        rng = default_rng(seed=42)

    exam_type_rvu_hour_df = pd.read_csv(
        PROJECT_DIR / "data" / f"exam_percent_rvu_{site}.csv")
    amounts = medicare_fee_by_exam if medicare else exam_type_rvu_dict
    rvu = 0

    # Pre-calculate lists to avoid repeated calls inside the loop
    patient_types = df.patient_type.to_list()
    arrival_hours = df.arrival_ts.apply(lambda x: 'h_' + str(int(x) + 7)).to_list()

    for i in range(df.shape[0]):
        exam_type = patient_types[i]
        exam_hour = arrival_hours[i]

        # Get ONE initial random number for this iteration
        random_num = rng.random()

        if exam_type == 'screen':
            screen_076 = \
            exam_type_rvu_hour_df.loc[exam_type_rvu_hour_df['exam_type_rvu'] == 'Screen Mammo 0.76', exam_hour].values[
                0]
            screen_060 = \
            exam_type_rvu_hour_df.loc[exam_type_rvu_hour_df['exam_type_rvu'] == 'Screen Mammo 0.6', exam_hour].values[0]

            total_screen = screen_076 + screen_060
            if total_screen > 0:  # Division by zero check
                screen_076_percent = screen_076 / total_screen
            else:
                screen_076_percent = 0.5  # Default to 50% chance

            if random_num < screen_076_percent:
                rvu += amounts['Screen Mammo 0.76']
            else:
                rvu += amounts['Screen Mammo 0.6']

        # --- Diagnostic Mammography (Individual or Combined) ---
        elif exam_type == 'dx mammo':
            dx_mammo_168 = \
            exam_type_rvu_hour_df.loc[exam_type_rvu_hour_df['exam_type_rvu'] == 'Dx Mammo 1.68', exam_hour].values[0]
            dx_mammo_0 = \
            exam_type_rvu_hour_df.loc[exam_type_rvu_hour_df['exam_type_rvu'] == 'Dx Mammo 0', exam_hour].values[0]
            dx_mammo_1 = \
            exam_type_rvu_hour_df.loc[exam_type_rvu_hour_df['exam_type_rvu'] == 'Dx Mammo 1', exam_hour].values[0]
            dx_mammo_081 = \
            exam_type_rvu_hour_df.loc[exam_type_rvu_hour_df['exam_type_rvu'] == 'Dx Mammo 0.81', exam_hour].values[0]

            total_dx_mammo = dx_mammo_168 + dx_mammo_0 + dx_mammo_1 + dx_mammo_081
            if total_dx_mammo > 0:  # Division by zero check
                dx_mammo_168_percent = dx_mammo_168 / total_dx_mammo
                dx_mammo_0_percent = dx_mammo_168_percent + dx_mammo_0 / total_dx_mammo
                dx_mammo_1_percent = dx_mammo_0_percent + dx_mammo_1 / total_dx_mammo
            else:
                # Default to uniform distribution (0.25, 0.5, 0.75)
                dx_mammo_168_percent = 0.25
                dx_mammo_0_percent = 0.5
                dx_mammo_1_percent = 0.75

            if random_num <= dx_mammo_168_percent:
                rvu += amounts['Dx Mammo 1.68']
            elif dx_mammo_168_percent < random_num <= dx_mammo_0_percent:
                rvu += amounts['Dx Mammo 0']
            elif dx_mammo_0_percent < random_num <= dx_mammo_1_percent:
                rvu += amounts['Dx Mammo 1']
            else:
                rvu += amounts['Dx Mammo 0.81']

        elif exam_type == 'dx us':
            rvu += amounts['Dx US 0.68']
        elif exam_type == 'screen us':
            rvu += amounts['Screen US 0.73']
        elif exam_type == 'mammo bx':
            rvu += amounts['Bx Mammo 4.1']
        elif exam_type == 'us bx':
            rvu += amounts['Bx US 3.91']
        elif exam_type == 'mri-guided bx':
            rvu += amounts['Bx MRI 4.45']

        elif exam_type == 'mri':
            # Use initial random_num for MMI logic
            mri_160 = exam_type_rvu_hour_df.loc[exam_type_rvu_hour_df['exam_type_rvu'] == 'MRI 1.6', exam_hour].values[
                0]
            mri_145 = exam_type_rvu_hour_df.loc[exam_type_rvu_hour_df['exam_type_rvu'] == 'MRI 1.45', exam_hour].values[
                0]
            mri_230 = exam_type_rvu_hour_df.loc[exam_type_rvu_hour_df['exam_type_rvu'] == 'MRI 2.3', exam_hour].values[
                0]
            mri_210 = exam_type_rvu_hour_df.loc[exam_type_rvu_hour_df['exam_type_rvu'] == 'MRI 2.1', exam_hour].values[
                0]

            total_mri = mri_160 + mri_145 + mri_210 + mri_230
            if total_mri > 0:  # Division by zero check
                mri_160_percent = mri_160 / total_mri
                mri_145_percent = mri_160_percent + mri_145 / total_mri
                mri_230_percent = mri_145_percent + mri_230 / total_mri
            else:
                mri_160_percent = 0.25
                mri_145_percent = 0.5
                mri_230_percent = 0.75

            if random_num <= mri_160_percent:
                rvu += amounts['MRI 1.6']
            elif mri_160_percent < random_num <= mri_145_percent:
                rvu += amounts['MRI 1.45']
            elif mri_145_percent < random_num <= mri_230_percent:
                rvu += amounts['MRI 2.3']
            else:
                rvu += amounts['MRI 2.1']

        # --- Combined Exams ---
        elif exam_type == 'dx mammo us':
            # Generate a new random number for the diagnostic portion
            random_num_2 = rng.random()

            dx_mammo_168 = exam_type_rvu_hour_df.loc[
                exam_type_rvu_hour_df['exam_type_rvu'] == 'Dx Mammo 1.68', exam_hour].values[0]
            dx_mammo_0 = \
            exam_type_rvu_hour_df.loc[exam_type_rvu_hour_df['exam_type_rvu'] == 'Dx Mammo 0', exam_hour].values[0]
            dx_mammo_1 = \
            exam_type_rvu_hour_df.loc[exam_type_rvu_hour_df['exam_type_rvu'] == 'Dx Mammo 1', exam_hour].values[0]
            dx_mammo_081 = exam_type_rvu_hour_df.loc[
                exam_type_rvu_hour_df['exam_type_rvu'] == 'Dx Mammo 0.81', exam_hour].values[0]

            total_dx_mammo = dx_mammo_168 + dx_mammo_0 + dx_mammo_1 + dx_mammo_081
            if total_dx_mammo > 0:  # Division by zero check
                dx_mammo_168_percent = dx_mammo_168 / total_dx_mammo
                dx_mammo_0_percent = dx_mammo_168_percent + dx_mammo_0 / total_dx_mammo
                dx_mammo_1_percent = dx_mammo_0_percent + dx_mammo_1 / total_dx_mammo
            else:
                dx_mammo_168_percent = 0.25
                dx_mammo_0_percent = 0.5
                dx_mammo_1_percent = 0.75

            if random_num_2 <= dx_mammo_168_percent:
                rvu += amounts['Dx Mammo 1.68']
            elif dx_mammo_168_percent < random_num_2 <= dx_mammo_0_percent:
                rvu += amounts['Dx Mammo 0']
            elif dx_mammo_0_percent < random_num_2 <= dx_mammo_1_percent:
                rvu += amounts['Dx Mammo 1']
            else:
                rvu += amounts['Dx Mammo 0.81']

            # The second component is Dx US, which is deterministic (0.68)
            rvu += amounts['Dx US 0.68']

        elif exam_type == 'screen + dx mammo':
            # --- Screen Mammo RVU (uses initial random_num)
            screen_076 = \
            exam_type_rvu_hour_df.loc[exam_type_rvu_hour_df['exam_type_rvu'] == 'Screen Mammo 0.76', exam_hour].values[
                0]
            screen_060 = \
            exam_type_rvu_hour_df.loc[exam_type_rvu_hour_df['exam_type_rvu'] == 'Screen Mammo 0.6', exam_hour].values[0]

            total_screen = screen_076 + screen_060
            if total_screen > 0:  # Division by zero check
                screen_076_percent = screen_076 / total_screen
            else:
                screen_076_percent = 0.5

            if random_num < screen_076_percent:
                rvu += amounts['Screen Mammo 0.76']
            else:
                rvu += amounts['Screen Mammo 0.6']

            # --- Dx Mammo RVU (uses a NEW random number)
            random_num_3 = rng.random()

            dx_mammo_168 = exam_type_rvu_hour_df.loc[
                exam_type_rvu_hour_df['exam_type_rvu'] == 'Dx Mammo 1.68', exam_hour].values[0]
            dx_mammo_0 = \
            exam_type_rvu_hour_df.loc[exam_type_rvu_hour_df['exam_type_rvu'] == 'Dx Mammo 0', exam_hour].values[0]
            dx_mammo_1 = \
            exam_type_rvu_hour_df.loc[exam_type_rvu_hour_df['exam_type_rvu'] == 'Dx Mammo 1', exam_hour].values[0]
            dx_mammo_081 = exam_type_rvu_hour_df.loc[
                exam_type_rvu_hour_df['exam_type_rvu'] == 'Dx Mammo 0.81', exam_hour].values[0]

            total_dx_mammo = dx_mammo_168 + dx_mammo_0 + dx_mammo_1 + dx_mammo_081
            if total_dx_mammo > 0:  # Division by zero check
                dx_mammo_168_percent = dx_mammo_168 / total_dx_mammo
                dx_mammo_0_percent = dx_mammo_168_percent + dx_mammo_0 / total_dx_mammo
                dx_mammo_1_percent = dx_mammo_0_percent + dx_mammo_1 / total_dx_mammo
            else:
                dx_mammo_168_percent = 0.25
                dx_mammo_0_percent = 0.5
                dx_mammo_1_percent = 0.75

            if random_num_3 <= dx_mammo_168_percent:
                rvu += amounts['Dx Mammo 1.68']
            elif dx_mammo_168_percent < random_num_3 <= dx_mammo_0_percent:
                rvu += amounts['Dx Mammo 0']
            elif dx_mammo_0_percent < random_num_3 <= dx_mammo_1_percent:
                rvu += amounts['Dx Mammo 1']
            else:
                rvu += amounts['Dx Mammo 0.81']

        elif exam_type == 'screen + dx us':
            # --- Screen Mammo RVU (uses initial random_num)
            screen_076 = \
            exam_type_rvu_hour_df.loc[exam_type_rvu_hour_df['exam_type_rvu'] == 'Screen Mammo 0.76', exam_hour].values[
                0]
            screen_060 = \
            exam_type_rvu_hour_df.loc[exam_type_rvu_hour_df['exam_type_rvu'] == 'Screen Mammo 0.6', exam_hour].values[0]

            total_screen = screen_076 + screen_060
            if total_screen > 0:  # Division by zero check
                screen_076_percent = screen_076 / total_screen
            else:
                screen_076_percent = 0.5

            if random_num < screen_076_percent:
                rvu += amounts['Screen Mammo 0.76']
            else:
                rvu += amounts['Screen Mammo 0.6']

            # --- Dx US RVU (deterministic 0.68)
            rvu += amounts['Dx US 0.68']

        elif exam_type == 'screen + dx mammo us':
            # --- Screen Mammo RVU (uses initial random_num)
            screen_076 = \
            exam_type_rvu_hour_df.loc[exam_type_rvu_hour_df['exam_type_rvu'] == 'Screen Mammo 0.76', exam_hour].values[
                0]
            screen_060 = \
            exam_type_rvu_hour_df.loc[exam_type_rvu_hour_df['exam_type_rvu'] == 'Screen Mammo 0.6', exam_hour].values[0]

            total_screen = screen_076 + screen_060
            if total_screen > 0:  # Division by zero check
                screen_076_percent = screen_076 / total_screen
            else:
                screen_076_percent = 0.5

            if random_num < screen_076_percent:
                rvu += amounts['Screen Mammo 0.76']
            else:
                rvu += amounts['Screen Mammo 0.6']

            # --- Dx Mammo RVU (uses a NEW random number)
            random_num_4 = rng.random()

            dx_mammo_168 = exam_type_rvu_hour_df.loc[
                exam_type_rvu_hour_df['exam_type_rvu'] == 'Dx Mammo 1.68', exam_hour].values[0]
            dx_mammo_0 = \
            exam_type_rvu_hour_df.loc[exam_type_rvu_hour_df['exam_type_rvu'] == 'Dx Mammo 0', exam_hour].values[0]
            dx_mammo_1 = \
            exam_type_rvu_hour_df.loc[exam_type_rvu_hour_df['exam_type_rvu'] == 'Dx Mammo 1', exam_hour].values[0]
            dx_mammo_081 = exam_type_rvu_hour_df.loc[
                exam_type_rvu_hour_df['exam_type_rvu'] == 'Dx Mammo 0.81', exam_hour].values[0]

            total_dx_mammo = dx_mammo_168 + dx_mammo_0 + dx_mammo_1 + dx_mammo_081
            if total_dx_mammo > 0:  # Division by zero check
                dx_mammo_168_percent = dx_mammo_168 / total_dx_mammo
                dx_mammo_0_percent = dx_mammo_168_percent + dx_mammo_0 / total_dx_mammo
                dx_mammo_1_percent = dx_mammo_0_percent + dx_mammo_1 / total_dx_mammo
            else:
                dx_mammo_168_percent = 0.25
                dx_mammo_0_percent = 0.5
                dx_mammo_1_percent = 0.75

            if random_num_4 <= dx_mammo_168_percent:
                rvu += amounts['Dx Mammo 1.68']
            elif dx_mammo_168_percent < random_num_4 <= dx_mammo_0_percent:
                rvu += amounts['Dx Mammo 0']
            elif dx_mammo_0_percent < random_num_4 <= dx_mammo_1_percent:
                rvu += amounts['Dx Mammo 1']
            else:
                rvu += amounts['Dx Mammo 0.81']

            # --- Dx US RVU (deterministic 0.68)
            rvu += amounts['Dx US 0.68']

    return rvu

ANALYSIS_FIRST_DAY = 29
ANALYSIS_DAYS = 365


def daily_log_files(folder, workflow, site, *, first_day=ANALYSIS_FIRST_DAY, last_day=None):
    if last_day is None:
        last_day = first_day + ANALYSIS_DAYS - 1
    files = {}
    prefix = f"clinic_patient_log_df_{workflow}"
    for run_dir in Path(folder).glob(f"log_{workflow}_*"):
        if not run_dir.is_dir():
            continue
        run = int(run_dir.name.rsplit("_", 1)[-1])
        # A rerun can leave both filename formats for the same day.
        for name in (f"{prefix}_{site}_seed_*.csv", f"{prefix}_seed_*.csv"):
            for file in run_dir.glob(name):
                day = int(file.stem.rsplit("_", 1)[-1])
                if first_day <= day <= last_day:
                    previous = files.get((run, day))
                    if previous is None or file.stat().st_mtime_ns >= previous.stat().st_mtime_ns:
                        files[run, day] = file
    return files


def completed_visits(file, workflow, end_hour, *, include_no_shows=False, include_canceled=False):
    log = pd.read_csv(file)
    exits = pd.to_numeric(log["exit_system_ts"], errors="coerce")
    completed = exits < end_hour
    if not include_no_shows:
        completed &= log["patient_type"].notna()
        if "no_show" in log:
            completed &= log["no_show"].ne("Yes")
    if workflow == "1ss" and not include_canceled and "recall_yn" in log:
        completed &= log["recall_yn"].ne("Yes")
    return log.loc[completed].assign(exit_system_ts=exits[completed])


def compare_daily_metric(path_log, path_log_1ss, site, end_hour, label, measure, *,
                         include_no_shows=False, include_canceled=False, change_in_minutes=False,
                         replication_ci=False, warm_up_days=ANALYSIS_FIRST_DAY):
    results = {}
    for workflow, folder in (("baseline", path_log), ("1ss", path_log_1ss)):
        rng = default_rng(seed=42)
        daily = {}
        files = daily_log_files(folder, workflow, site, first_day=warm_up_days)
        for key, file in sorted(files.items()):
            visits = completed_visits(
                file, workflow, end_hour, include_no_shows=include_no_shows,
                include_canceled=include_canceled,
            )
            value = measure(visits, workflow, rng)
            if pd.notna(value):
                daily[key] = value
        if not daily:
            raise ValueError(f"No usable {workflow} days for {label} in {folder}")
        values = list(daily.values())
        results[workflow] = daily
        print(f"{workflow}: mean {label} {np.mean(values):.2f}, "
              f"SD {np.std(values):.2f}, {len(values)} logged days")
        if not replication_ci and len(values) >= 8:
            print(f"{workflow} normality test:", stats.normaltest(values))

    baseline, one_stop = results["baseline"], results["1ss"]
    baseline_mean = np.mean(list(baseline.values()))
    change = np.mean(list(one_stop.values())) - baseline_mean
    if change_in_minutes:
        print(f"Change (1SS minus baseline): {change:+.2f} minutes")
    if baseline_mean == 0:
        print("Percent change from baseline: undefined (baseline mean is zero)")
    else:
        print(f"Percent change from baseline: {100 * (change / baseline_mean):+.2f}%")

    paired_days = sorted(baseline.keys() & one_stop.keys())
    if replication_ci:
        report_replication_difference(baseline, one_stop, paired_days, label)
    elif paired_days:
        paired_baseline = [baseline[key] for key in paired_days]
        paired_1ss = [one_stop[key] for key in paired_days]
        if paired_baseline == paired_1ss:
            print(f"Wilcoxon test ({len(paired_days)} paired days): all differences are zero")
        else:
            print(f"Wilcoxon test ({len(paired_days)} paired days):",
                  wilcoxon(paired_baseline, paired_1ss))
    else:
        print("Wilcoxon test skipped because no run and day pairs matched.")
    return list(baseline.values()), list(one_stop.values())


def report_replication_difference(baseline, one_stop, paired_days, label):
    if not paired_days:
        print("Paired replication comparison unavailable (no matching run and day pairs).")
        return

    by_run = {}
    for run, day in paired_days:
        key = (run, day)
        by_run.setdefault(run, []).append(one_stop[key] - baseline[key])

    differences = [np.mean(daily) for daily in by_run.values()]
    n = len(differences)
    d_bar = np.mean(differences)
    print(f"Mean paired difference (d-bar, 1SS minus baseline): {d_bar:+.2f} {label} "
          f"({n} paired replications, {len(paired_days)} matched days)")
    if n < 2:
        print("95% confidence interval unavailable (requires at least two paired replications).")
        return

    margin = stats.t.ppf(0.975, n - 1) * np.std(differences, ddof=1) / np.sqrt(n)
    print(f"95% confidence interval: [{d_bar - margin:+.2f}, {d_bar + margin:+.2f}] {label}")
    statistic, p_value = exact_paired_wilcoxon(differences)
    print(f"Exact Wilcoxon signed-rank test ({n} paired replications): "
          f"W={statistic:g}, p={p_value:.8g}")


def exact_paired_wilcoxon(differences):
    """Calculate the two-sided signed-rank test over all possible sign assignments."""
    delta = np.round(np.asarray(differences, dtype=float), 9)
    nonzero = delta[delta != 0]
    if not len(nonzero):
        return 0.0, 1.0

    ranks = stats.rankdata(np.abs(nonzero), method="average")
    observed = ranks[nonzero > 0].sum()
    rank_total = ranks.sum()
    statistic = min(observed, rank_total - observed)
    extreme = sum(
        min(positive_sum, rank_total - positive_sum) <= statistic
        for positive_sum in (sum(assignment) for assignment in product(*((0, rank) for rank in ranks)))
    )
    return statistic, extreme / (2 ** len(ranks))


def compare_ruv_end_hour(path_log, path_log_1ss, site="Site_1", end_hour=10, *, warm_up_days=ANALYSIS_FIRST_DAY):
    fees = {"baseline": [], "1ss": []}
    fee_rngs = {workflow: default_rng(seed=42) for workflow in fees}

    def measure(visits, workflow, rng):
        if "scheduled_patient_type" in visits:
            rvu = matched_rvu(visits, site)
            fee = matched_rvu(visits, site, medicare=True)
        else:
            rvu = get_rvu(visits, site=site, rng=rng)
            fee = get_rvu(visits, site=site, rng=fee_rngs[workflow], medicare=True)
        if pd.notna(rvu):
            fees[workflow].append(fee)
        return rvu

    results = compare_daily_metric(
        path_log, path_log_1ss, site, end_hour, "expected unadjusted RVU/day", measure,
        replication_ci=True, warm_up_days=warm_up_days,
    )

    workdays = 260
    daily_fee = {workflow: np.mean(values) for workflow, values in fees.items()}
    # Use the same exam valuations for adjusted RVUs and reimbursement.
    adjusted_daily_rvu = {
        workflow: daily / MEDICARE_CONVERSION_FACTOR_2025
        for workflow, daily in daily_fee.items()
    }
    print("2025 GPCI-adjusted total RVUs (Los Angeles locality 18)")
    for workflow, daily in adjusted_daily_rvu.items():
        print(f"{workflow}: {daily:,.4f} RVUs/day")
    adjusted_change = adjusted_daily_rvu["1ss"] - adjusted_daily_rvu["baseline"]
    print(f"Change (1SS minus baseline): {adjusted_change:+,.4f} RVUs/day")

    print("Estimated 2025 Medicare fee schedule amount (Los Angeles locality 18)")
    for workflow, daily in daily_fee.items():
        print(f"{workflow}: ${daily:,.2f}/day, ${daily * workdays:,.2f}/year ({workdays} workdays)")
    change = daily_fee["1ss"] - daily_fee["baseline"]
    sign = "+" if change >= 0 else "-"
    print(f"Change (1SS minus baseline): {sign}${abs(change):,.2f}/day, "
          f"{sign}${abs(change * workdays):,.2f}/year")
    return results


def plot_deferred_followups_warmup(baseline_folders, destination, *, warm_up_days=ANALYSIS_FIRST_DAY):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    last_day = max(60, warm_up_days + 31)
    files_by_site = {
        site: daily_log_files(folder, "baseline", site, first_day=0, last_day=last_day - 1)
        for site, folder in baseline_folders.items()
    }
    runs = sorted({run for files in files_by_site.values() for run, _ in files})
    if not runs:
        raise ValueError("No baseline logs available for the warm-up plot.")

    counts = np.zeros(last_day)
    for site, files in files_by_site.items():
        for run in runs:
            for day in range(last_day):
                file = files.get((run, day))
                if file is None:
                    raise ValueError(f"Missing baseline warm-up log for {site}, run {run}, day {day + 1}.")
                with file.open(newline="", encoding="utf-8-sig") as stream:
                    rows = csv.DictReader(stream)
                    if not {"recall_yn", "no_show"}.issubset(rows.fieldnames or ()):
                        raise ValueError(f"Missing recall or attendance column in {file}")
                    counts[day] += sum(
                        row["recall_yn"] == "Yes" and row["no_show"] == "No" for row in rows
                    )

    days = np.arange(1, last_day + 1)
    mean = counts / len(runs)
    first_analysis_day = warm_up_days + 1
    figure = Figure(figsize=(8.5, 4.3))
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    if warm_up_days:
        ax.axvspan(1, first_analysis_day - 0.5, color="#e9eef2")
    ax.plot(days, mean, color="#8eacbd", lw=1.2, label="Daily mean")
    ax.plot(days[6:], np.convolve(mean, np.ones(7) / 7, "valid"),
            color="#17475d", lw=2.4, label="7-day trailing mean")
    ax.axvline(first_analysis_day, color="#424d57", ls="--", lw=1.3)
    ax.text(first_analysis_day + 0.8, 0.96, f"Analysis starts on day {first_analysis_day}",
            transform=ax.get_xaxis_transform(), va="top", fontsize=9)
    ax.set(xlim=(1, last_day), ylim=(0, max(1, max(mean) * 1.21)),
           xlabel="Simulation day", ylabel="Attended recall follow-ups per day")
    ax.set_title("Deferred diagnostic follow-ups during warm-up", loc="left", weight="bold")
    ax.legend(frameon=False, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    sites = "summed across five sites" if len(baseline_folders) == 5 else next(iter(baseline_folders))
    figure.text(.13, .015, f"Baseline workflow, {sites}, averaged over {len(runs)} replications.",
                fontsize=9, color="#424d57")
    figure.tight_layout(rect=(0, .05, 1, 1))
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=300)
    print(f"Saved deferred-follow-up warm-up plot: {destination}")
    return destination


EXAM_REPORT_LABELS = {
    "screen": "Screening mammography",
    "dx mammo": "Diagnostic mammography",
    "dx us": "Diagnostic ultrasound",
    "screen us": "Screening ultrasound",
    "mammo bx": "Mammography-guided biopsy",
    "us bx": "Ultrasound-guided biopsy",
    "mri-guided bx": "MRI-guided biopsy",
    "mri": "MRI",
    "dx mammo us": "Diagnostic mammography + ultrasound",
    "other": "Other or unspecified exam type",
}


def compare_rvu_by_type(path_log, path_log_1ss, site="Site_1", end_hour=100, *, warm_up_days=ANALYSIS_FIRST_DAY):
    labels = EXAM_REPORT_LABELS
    baseline = daily_log_files(path_log, "baseline", site, first_day=warm_up_days)
    one_stop = daily_log_files(path_log_1ss, "1ss", site, first_day=warm_up_days)
    paired_days = sorted(baseline.keys() & one_stop.keys())
    if not paired_days:
        raise ValueError("No matching baseline and 1SS days for the RVU comparison.")

    summaries = []
    run_means = {}
    day_index = pd.MultiIndex.from_tuples(paired_days, names=["run", "day"])
    for workflow, files in (("baseline", baseline), ("1ss", one_stop)):
        daily_totals = []
        for day in paired_days:
            totals = dict.fromkeys(labels, 0.0)
            path = files[day]
            visits = completed_visits(path, workflow, end_hour)
            if "scheduled_patient_type" not in visits:
                raise ValueError(f"RVU by type requires matched-schedule logs: {path}")
            for exam, value in matched_rvu_components(visits, site):
                totals[exam] += value
            daily_totals.append(totals)

        daily_rvu = pd.DataFrame(daily_totals, index=day_index).rename(columns=labels)
        daily_rvu["Total"] = daily_rvu.sum(axis=1)
        run_means[workflow] = daily_rvu.groupby(level="run").mean()
        label = "1SS" if workflow == "1ss" else "Baseline"
        summaries.append(pd.DataFrame({
            label: daily_rvu.mean(),
            f"{label} SD": daily_rvu.std(ddof=0),
        }))

    report = pd.concat(summaries, axis=1)
    report["1SS minus baseline"] = report["1SS"] - report["Baseline"]
    baseline_rvu = report["Baseline"].replace(0, np.nan)
    report["Change (%)"] = 100 * (report["1SS minus baseline"] / baseline_rvu)
    # Pair run averages because a moved workup links two days within a run.
    differences = run_means["1ss"] - run_means["baseline"]
    n_runs = len(differences)
    report["Wilcoxon p"] = np.nan
    report["Holm p"] = np.nan
    if n_runs >= 2:
        for exam in report.index.drop(labels["other"]):
            _, p_value = exact_paired_wilcoxon(differences[exam])
            report.at[exam, "Wilcoxon p"] = p_value

        exam_rows = [label for exam, label in labels.items() if exam != "other"]
        exam_p = report.loc[exam_rows, "Wilcoxon p"].sort_values()
        adjusted = (exam_p * np.arange(len(exam_p), 0, -1)).cummax().clip(upper=1.0)
        report.loc[adjusted.index, "Holm p"] = adjusted

    report.index.name = "Exam type"
    print(f"Expected RVU per day by exam type ({len(paired_days)} paired days)")
    print(f"Two-sided Wilcoxon signed-rank tests on paired run means ({n_runs} paired runs). "
          "Holm adjustment covers exam types only.")
    print(report.to_string(
        na_rep="-",
        float_format=lambda value: f"{value:.2f}",
        formatters={column: lambda value: f"{value:.4g}" for column in ("Wilcoxon p", "Holm p")},
    ))
    return report


def work_ruv_end_hour(path_log_1ss, site='Site_1', end_hour=10):
    rvu_list_1ss = []

    rng = default_rng(seed=42)

    # --- 1ss RVU Calculation ---
    for daily_log in os.listdir(path_log_1ss):
        for daily_log_1 in os.listdir(path_log_1ss + daily_log):
            try:
                number_str = daily_log_1.split('_')[-1].replace('.csv', '').strip()
                number = int(number_str)
            except ValueError:
                continue

            if 393 >= number >= 29:
                log_df_1ss = pd.read_csv(path_log_1ss + daily_log + '/' + daily_log_1)
                log_df_1ss['exit_system_ts'] = pd.to_numeric(log_df_1ss['exit_system_ts'], errors='coerce')
                complete_df_1ss = log_df_1ss[log_df_1ss.exit_system_ts < end_hour]

                # Pass the single RNG object
                rvu_daily_1ss = get_rvu(complete_df_1ss, site=site, rng=rng)
                rvu_list_1ss.append(rvu_daily_1ss)


    print('Mean wRVU/day within ', end_hour, 'hours - 1ss: ', np.nanmean(rvu_list_1ss), ', sd: ',
          np.nanstd(rvu_list_1ss))

EXAM_COMPONENTS = {
    "dx mammo us": ("dx mammo", "dx us"),
    "screen + dx mammo": ("screen", "dx mammo"),
    "screen + dx us": ("screen", "dx us"),
    "screen + dx mammo us": ("screen", "dx mammo", "dx us"),
}


def compare_exam_volumne_end_hour(path_log, path_log_1ss, end_hour=100, site="Site_1", *, warm_up_days=ANALYSIS_FIRST_DAY):
    exam_counts = {visit_type: len(exams) for visit_type, exams in EXAM_COMPONENTS.items()}
    def count_exams(visits, workflow, rng):
        counts = visits["patient_type"].map(exam_counts).fillna(1)
        if "no_show" in visits:
            counts = counts.mask(visits["no_show"].eq("Yes"), 1)
        return counts.sum()

    return compare_daily_metric(
        path_log, path_log_1ss, site, end_hour, "exams/day",
        count_exams, include_no_shows=True,
        replication_ci=True,
        warm_up_days=warm_up_days,
    )


def compare_exam_volume_by_type(path_log, path_log_1ss, site="Site_1", end_hour=100, *,
                                warm_up_days=ANALYSIS_FIRST_DAY):
    labels = EXAM_REPORT_LABELS
    summaries = {}
    logged_days = {}
    for workflow, folder in (("baseline", path_log), ("1ss", path_log_1ss)):
        files = daily_log_files(folder, workflow, site, first_day=warm_up_days)
        if not files:
            raise ValueError(f"No usable {workflow} days for exam volume by type in {folder}")

        totals = dict.fromkeys(labels, 0)
        for file in files.values():
            visits = completed_visits(file, workflow, end_hour, include_no_shows=True)
            no_show = visits["no_show"].eq("Yes") if "no_show" in visits else pd.Series(False, index=visits.index)
            attended_types = visits.loc[~no_show, "patient_type"].fillna("other")
            for visit_type, count in attended_types.value_counts().items():
                if visit_type in ("dx mammo us", "screen + dx mammo us"):
                    totals["dx mammo us"] += 2 * count
                    if visit_type.startswith("screen + "):
                        totals["screen"] += count
                    continue
                for exam in EXAM_COMPONENTS.get(visit_type, (visit_type,)):
                    totals[exam if exam in totals else "other"] += count

            # A missed combined appointment counts once, as it does in exam-volume.
            scheduled_types = visits.get("scheduled_patient_type", visits["patient_type"])
            no_show_types = scheduled_types.where(scheduled_types.notna(), visits["patient_type"])
            for visit_type, count in no_show_types[no_show].fillna("other").value_counts().items():
                totals[visit_type if visit_type in totals else "other"] += count

        label = "Baseline" if workflow == "baseline" else "1SS"
        logged_days[label] = len(files)
        summaries[label] = pd.Series(totals).rename(index=labels) / len(files)

    report = pd.DataFrame(summaries)
    report.loc["Total"] = report.sum()
    report["1SS minus baseline"] = report["1SS"] - report["Baseline"]
    report.index.name = "Exam type"
    print(f"Exams per day by type, including no-show slots "
          f"({logged_days['Baseline']} baseline days, {logged_days['1SS']} 1SS days)")
    print(report.to_string(float_format=lambda value: f"{value:.3f}"))
    return report


def compare_pt_volumne_end_hour(path_log, path_log_1ss, site="Site_1", end_hour=100, *, warm_up_days=ANALYSIS_FIRST_DAY):
    return compare_daily_metric(
        path_log, path_log_1ss, site, end_hour, "patients/day",
        lambda visits, workflow, rng: len(visits),
        include_no_shows=True,
        replication_ci=True,
        warm_up_days=warm_up_days,
    )


def report_ai_false_positives(folder, site, end_hour, *, warm_up_days=ANALYSIS_FIRST_DAY):
    files = daily_log_files(folder, "1ss", site, first_day=warm_up_days)
    if not files:
        raise ValueError(f"No usable 1SS days for AI false positives in {folder}")

    required = {"ai_positive", "radiologist_agreed_with_ai", "begin_ai_assess_ts", "end_ai_assess_ts"}
    daily_counts = []
    daily_review_minutes = []
    for file in files.values():
        visits = completed_visits(file, "1ss", end_hour)
        missing = required.difference(visits.columns)
        if missing:
            raise ValueError(f"Missing AI false-positive log columns in {file}: {', '.join(sorted(missing))}")
        false_positives = visits.loc[
            visits["ai_positive"].eq("Yes") & visits["radiologist_agreed_with_ai"].eq("No")
        ]
        if "begin_ai_rad_review_ts" in visits.columns:
            begin_col, end_col = "begin_ai_rad_review_ts", "end_ai_rad_review_ts"
        else:
            begin_col, end_col = "begin_ai_assess_ts", "end_ai_assess_ts"
        begin = pd.to_numeric(false_positives[begin_col], errors="coerce")
        end = pd.to_numeric(false_positives[end_col], errors="coerce")
        duration = end - begin
        if not np.isfinite(duration).all() or duration.lt(0).any():
            raise ValueError(f"Invalid radiologist review timestamps for AI false positives in {file}")
        daily_counts.append(len(false_positives))
        daily_review_minutes.append(duration.sum() * 60)

    print(f"1SS ({len(files)} logged days)")
    print(f"Average number of AI-flagged false positives/day: {np.mean(daily_counts):.2f}")
    print(f"Average radiologist time spent reviewing AI-flagged false positives/day (min): "
          f"{np.mean(daily_review_minutes):.2f}")


def baseline_patient_volume_cv(folder, site, end_hour, *, warm_up_days=ANALYSIS_FIRST_DAY):
    files = daily_log_files(folder, "baseline", site, first_day=warm_up_days)
    if not files:
        raise ValueError(f"No usable baseline days for patient-volume CV in {folder}")

    counts = [
        len(completed_visits(file, "baseline", end_hour, include_no_shows=True))
        for file in files.values()
    ]
    mean = np.mean(counts)
    sd = np.std(counts, ddof=0)
    return {
        "Mean patients/day": mean,
        "SD patients/day": sd,
        "CV (SD / mean)": sd / mean if mean else np.nan,
        "Logged days": len(counts),
    }


def report_simulated_visits(folder, site, *, warm_up_days=ANALYSIS_FIRST_DAY):
    files = daily_log_files(folder, "baseline", site, first_day=warm_up_days)
    if not files:
        raise ValueError(f"No usable baseline days for simulated visits in {folder}")

    total = 0
    for file in files.values():
        with file.open(newline="", encoding="utf-8-sig") as stream:
            rows = csv.reader(stream)
            if not next(rows, None):
                raise ValueError(f"Missing baseline log header in {file}")
            total += sum(1 for row in rows if row)

    mean_daily = total / len(files)
    print(f"{site}: {total:,} simulated visits ({len(files):,} logged days, including no-shows)")
    print(f"  {mean_daily:,.2f} scheduled visits/day; {mean_daily * 260:,.0f} estimated visits/year (260 workdays)")
    return total, mean_daily


def count_screening_recalls(folder, site, *, warm_up_days=ANALYSIS_FIRST_DAY):
    files = daily_log_files(folder, "baseline", site, first_day=warm_up_days)
    if not files:
        raise ValueError(f"No usable baseline days for screening recalls in {folder}")

    recalls = 0
    required = {"patient_type", "RSS_recall"}
    for file in files.values():
        with file.open(newline="", encoding="utf-8-sig") as stream:
            rows = csv.DictReader(stream)
            if not required.issubset(rows.fieldnames or ()):
                raise ValueError(f"Missing screening recall log columns in {file}")
            recalls += sum(
                row["patient_type"] == "screen" and row["RSS_recall"] == "Yes"
                for row in rows
            )
    return recalls


SAME_DAY_COMPLETION_COLUMNS = [
    "release_rad_dx_mammo_us_us_after_ai_ts",
    "release_rad_dx_mammo_after_ai_ts",
    "release_rad_dx_us_after_ai_ts",
]


def report_second_visits_avoided(folder, site, end_hour, *, warm_up_days=ANALYSIS_FIRST_DAY):
    files = daily_log_files(folder, "1ss", site, first_day=warm_up_days)
    if not files:
        raise ValueError(f"No usable 1SS days for second visits avoided in {folder}")

    required = set(SAME_DAY_COMPLETION_COLUMNS) | {"dx_scheduled_no_show"}
    counts = []
    for file in files.values():
        visits = completed_visits(file, "1ss", end_hour)
        missing = required.difference(visits.columns)
        if missing:
            raise ValueError(f"Missing second-visit log columns in {file}: {', '.join(sorted(missing))}")
        completed = visits[SAME_DAY_COMPLETION_COLUMNS].notna().any(axis=1)
        would_attend = visits["dx_scheduled_no_show"].eq("No")
        counts.append((completed & would_attend).sum())

    mean = np.mean(counts)
    print(f"Average patients saved a second clinic visit/day: {mean:.2f} ({len(counts)} logged days)")
    print(f"Estimated patients saved a second clinic visit/year: {mean * 260:.2f} (260 workdays)")
    return mean


def compare_operating_time(path_log, path_log_1ss, end_hour=100, site="Site_1", *, warm_up_days=ANALYSIS_FIRST_DAY):
    return compare_daily_metric(
        path_log, path_log_1ss, site, end_hour, "operating hours/day",
        lambda visits, workflow, rng: visits["exit_system_ts"].max() if len(visits) else 0,
        replication_ci=True,
        warm_up_days=warm_up_days,
    )


expected_exam_time_dict = {'screen': 0.05+0.17+0.03+0.017+0.03+0.17,
                           'dx mammo us': 0.05+0.17+0.03+0.017+0.03+0.417+0.083+0.417+0.083,
                           'dx mammo': 0.05+0.17+0.03+0.017+0.03+0.417+0.083,
                           'dx us': 0.05+0.17+0.03+0.017+0.03+0.417+0.083,
                           'screen us': 0.05+0.17+0.03+0.017+0.03+0.25,
                           'mri': 0.05,
                           'mri-guided bx': 0.05+0.5+0.417+0.083,
                           'mammo bx': 0.05+0.17+0.03+0.017+0.03+0.17+0.75+0.417+0.083,
                           'us bx': 0.05+0.17+0.03+0.017+0.03+0.03+0.75+0.417+0.083,
                           'screen + dx mammo us': 0.05+0.17+0.03+0.017+0.03+0.25+0.17+0.417+0.083+0.417+0.083,
                           'screen + dx mammo': 0.05+0.17+0.03+0.017+0.03+0.25+0.17+0.417+0.083,
                           'screen + dx us': 0.05+0.17+0.03+0.017+0.03+0.25+0.17+0.417+0.083}

def compare_waiting_time(path_log, path_log_1ss, end_hour=100, site="Site_1", *, warm_up_days=ANALYSIS_FIRST_DAY):
    def mean_wait(visits, workflow, rng):
        expected = visits["patient_type"].map(expected_exam_time_dict)
        if workflow == "1ss":
            if "begin_ai_rad_review_ts" in visits.columns:
                # Combined visits already include the old 15-minute estimate.
                expected -= 0.25 * visits["patient_type"].str.startswith("screen + ", na=False)
                for start_col, end_col in (
                    ("begin_ai_assess_ts", "end_ai_assess_ts"),
                    ("begin_ai_rad_review_ts", "end_ai_rad_review_ts"),
                ):
                    start = pd.to_numeric(visits[start_col], errors="coerce")
                    end = pd.to_numeric(visits[end_col], errors="coerce")
                    expected += (end - start).fillna(0)
            else:
                expected += 0.25 * visits["patient_type"].eq("screen")
        time_in_clinic = visits["exit_system_ts"] - pd.to_numeric(
            visits["arrival_ts"], errors="coerce"
        )
        return (time_in_clinic - expected).mean() * 60

    return compare_daily_metric(
        path_log, path_log_1ss, site, end_hour, "daily mean estimated wait (minutes)",
        mean_wait, change_in_minutes=True,
        replication_ci=True,
        warm_up_days=warm_up_days,
    )


def compare_length_of_stay(path_log, path_log_1ss, end_hour=100, site="Site_1", *, warm_up_days=ANALYSIS_FIRST_DAY):
    baseline = daily_log_files(path_log, "baseline", site, first_day=warm_up_days)
    one_stop = daily_log_files(path_log_1ss, "1ss", site, first_day=warm_up_days)
    paired_days = sorted(baseline.keys() & one_stop.keys())
    if not paired_days:
        raise ValueError("No matching baseline and 1SS days for the length-of-stay comparison.")

    reports = []
    run_means = {}
    for workflow, files in (("baseline", baseline), ("1ss", one_stop)):
        daily_stays = []
        for run, day in paired_days:
            visits = completed_visits(files[run, day], workflow, end_hour)
            arrivals = pd.to_numeric(visits["arrival_ts"], errors="coerce")
            minutes = (visits["exit_system_ts"] - arrivals) * 60
            valid = np.isfinite(minutes) & minutes.ge(0)
            daily_stays.append(
                visits.loc[valid, ["patient_type"]].assign(run=run, minutes=minutes.loc[valid])
            )
        stays = pd.concat(daily_stays, ignore_index=True)
        groups = stays.groupby("patient_type")["minutes"]
        run_means[workflow] = stays.groupby(["run", "patient_type"])["minutes"].mean()
        label = "Baseline" if workflow == "baseline" else "1SS"
        summary = pd.DataFrame({
            f"{label} mean": groups.mean(),
            f"{label} SD": groups.std(ddof=0),
            f"{label} median": groups.median(),
            f"{label} p90": groups.quantile(0.90),
        })
        reports.append(summary)

    patient_type_order = [
        "screen", "dx mammo", "dx us", "dx mammo us",
        "screen + dx mammo", "screen + dx mammo us", "screen + dx us",
        "screen us", "mammo bx", "us bx",
    ]
    report = pd.concat(reports, axis=1)
    report = report.reindex([
        patient_type for patient_type in patient_type_order
        if patient_type in report.index or patient_type == "mammo bx"
    ])
    paired = pd.concat(run_means, axis=1).dropna()
    differences = (paired["1ss"] - paired["baseline"]).groupby(level="patient_type")
    n = differences.size().reindex(report.index, fill_value=0)
    mean = differences.mean().reindex(report.index)
    eligible = n.ge(2)
    margin = pd.Series(np.nan, index=report.index)
    margin.loc[eligible] = (
        stats.t.ppf(0.975, n[eligible] - 1)
        * differences.std().reindex(report.index)[eligible] / np.sqrt(n[eligible])
    )
    report["Mean paired difference (min)"] = mean
    report["95% CI (min)"] = [
        f"[{lower:.2f}, {upper:.2f}]" if pd.notna(lower) else np.nan
        for lower, upper in zip(mean - margin, mean + margin)
    ]
    def wilcoxon_pvalue(values):
        if len(values) < 2:
            return np.nan
        _, p_value = exact_paired_wilcoxon(values)
        return p_value

    report["Paired Wilcoxon p-value"] = differences.apply(wilcoxon_pvalue).reindex(report.index)
    baseline_mean = report["Baseline mean"].replace(0, np.nan)
    report["Change (%)"] = 100 * (report["1SS mean"] - report["Baseline mean"]) / baseline_mean
    for label in ("Baseline", "1SS"):
        report[f"{label} mean (SD)"] = [
            f"{avg:.2f} ({sd:.2f})" if pd.notna(avg) else np.nan
            for avg, sd in zip(report[f"{label} mean"], report[f"{label} SD"])
        ]

    report = report[[
        "Baseline median", "Baseline p90", "1SS median", "1SS p90",
        "Baseline mean (SD)", "1SS mean (SD)", "Paired Wilcoxon p-value",
        "Change (%)", "Mean paired difference (min)", "95% CI (min)",
    ]]
    report.index.name = "Patient type"
    print(f"Length of stay in minutes ({len(paired_days)} paired days)")
    print(report.to_string(
        na_rep="-", float_format=lambda value: f"{value:.2f}",
        formatters={"Paired Wilcoxon p-value": lambda value: f"{value:.4g}"},
    ))
    return report


def compare_days_saved(path_log_1ss, end_hour=100, site="Site_1", *, warm_up_days=ANALYSIS_FIRST_DAY):
    files = daily_log_files(path_log_1ss, "1ss", site, first_day=warm_up_days)
    if not files:
        raise ValueError(f"No usable 1SS days for days saved in {path_log_1ss}")

    required = set(SAME_DAY_COMPLETION_COLUMNS) | {"dx_in_days"}
    days_saved = 0.0
    eligible_count = 0
    same_day_count = 0
    for file in files.values():
        visits = completed_visits(file, "1ss", end_hour)
        missing = required.difference(visits.columns)
        if missing:
            raise ValueError(f"Missing days-saved log columns in {file}: {', '.join(sorted(missing))}")
        deferred_days = pd.to_numeric(visits["dx_in_days"], errors="coerce")
        eligible = np.isfinite(deferred_days) & deferred_days.gt(0)
        completed_same_day = eligible & visits[SAME_DAY_COMPLETION_COLUMNS].notna().any(axis=1)
        eligible_count += int(eligible.sum())
        same_day_count += int(completed_same_day.sum())
        days_saved += deferred_days[completed_same_day].sum()

    return days_saved, eligible_count, same_day_count


def rad_review_time(path_log_1ss, end_hour=100):
    rad_review_time_1ss = 0
    count = 0

    for daily_log in os.listdir(path_log_1ss):
        for daily_log_1 in os.listdir(path_log_1ss + daily_log):
            number = int(daily_log_1[31:-4])
            if 393 >= number >= 29:
                file_path = os.path.join(path_log_1ss, daily_log, daily_log_1)

                try:
                    log_df_1ss = pd.read_csv(file_path)
                except pd.errors.EmptyDataError:
                    continue  # skip empty files

                log_df_1ss['exit_system_ts'] = pd.to_numeric(
                    log_df_1ss['exit_system_ts'], errors='coerce'
                )

                complete_df_1ss = log_df_1ss[
                    log_df_1ss.exit_system_ts < end_hour
                    ]

                rad_review_time_1ss += complete_df_1ss.loc[
                    complete_df_1ss['ai_result'] == 'FP',
                    'ai_assess_time'
                ].sum(skipna=True)

                count += complete_df_1ss.loc[
                    complete_df_1ss['ai_result'] == 'FP'
                    ].shape[0]

    print("Mean rad review AI-flagged FP: ", rad_review_time_1ss/3650*60) # in min
    print("Mean num of FPs/day: ", count/3650)


if __name__ == "__main__":
    if __package__:
        from .run_simulation import (
            BASELINE_RECALL_RATE, DEFAULT_ACCEPT_RATE, DEFAULT_AI_RECALL_SENSITIVITY, DEFAULT_NO_SHOW_RATE,
            NO_SHOW_MODELS, add_staffing_arguments, staffing_selection,
            ai_flag_probabilities, matched_schedule_output_dir, site_output_dir, workflow_output_dir,
        )
    else:
        from run_simulation import (
            BASELINE_RECALL_RATE, DEFAULT_ACCEPT_RATE, DEFAULT_AI_RECALL_SENSITIVITY, DEFAULT_NO_SHOW_RATE,
            NO_SHOW_MODELS, add_staffing_arguments, staffing_selection,
            ai_flag_probabilities, matched_schedule_output_dir, site_output_dir, workflow_output_dir,
        )

    tasks = {
        "rvu": compare_ruv_end_hour,
        "rvu-warmup": plot_deferred_followups_warmup,
        "rvu-by-type": compare_rvu_by_type,
        "exam-volume": compare_exam_volumne_end_hour,
        "exam-volume-by-type": compare_exam_volume_by_type,
        "patient-volume": compare_pt_volumne_end_hour,
        "baseline-patient-volume-cv": baseline_patient_volume_cv,
        "waiting-time": compare_waiting_time,
        "length-of-stay": compare_length_of_stay,
        "operating-hours": compare_operating_time,
        "ai-false-positives": report_ai_false_positives,
        "second-visits-avoided": report_second_visits_avoided,
        "days-saved": compare_days_saved,
        "simulated-visits": report_simulated_visits,
        "screening-recalls": count_screening_recalls,
    }
    parser = argparse.ArgumentParser(description="Compare baseline and 1SS outcomes.")
    sites = [f"Site_{i}" for i in range(1, 6)]
    parser.add_argument("--site", choices=[*sites, "all"], default="Site_1",
                        help="Use all for supported five-site reports.")
    parser.add_argument("--task", type=lambda value: value.replace(" ", "-").replace("_", "-"),
                        choices=tasks, default="rvu")
    parser.add_argument(
        "--end-hour", type=float, default=10,
        help="Exclusive exit-time cutoff in hours since 7 a.m. Default: 10.",
    )
    add_staffing_arguments(parser)
    parser.add_argument("--no-show-rate", type=float, default=DEFAULT_NO_SHOW_RATE,
                        help="Select the saved flat-rate output folder. Ignored for historical mode.")
    parser.add_argument("--accept-rate", type=float, default=DEFAULT_ACCEPT_RATE,
                        help="Select the saved same-day acceptance rate for 1SS.")
    parser.add_argument("--no-show-model", choices=NO_SHOW_MODELS, default="flat",
                        help="Select saved flat-rate or historical no-show results.")
    parser.add_argument("--ai-recall-sensitivity", type=float, default=DEFAULT_AI_RECALL_SENSITIVITY,
                        help="Select the saved 1SS AI recall sensitivity.")
    parser.add_argument("--ai-positive-rate", type=float)
    parser.add_argument("--radiologist-agreement-rate", type=float)
    parser.add_argument(
        "--warm-up-days", type=int, default=ANALYSIS_FIRST_DAY,
        help="Number of initial simulation days to exclude. The next 365 days are analyzed. Default: 29.",
    )
    parser.add_argument("--diagnostic-refill-rate", type=float, default=0.0,
                        help="Select the saved 1SS diagnostic refill scenario.")
    parser.add_argument("--service-sd-multiplier", type=int, choices=(1, 2), default=1,
                        help="Select doubled service-time SD results for waiting-time analysis.")
    args = parser.parse_args()
    if args.service_sd_multiplier != 1 and args.task != "waiting-time":
        parser.error("--service-sd-multiplier 2 is available for --task waiting-time")
    if args.site == "all" and args.task not in {
        "second-visits-avoided", "simulated-visits", "screening-recalls", "exam-volume-by-type", "rvu-by-type",
        "baseline-patient-volume-cv", "days-saved", "rvu-warmup", "waiting-time",
    }:
        parser.error("--site all is unavailable for this task")
    if not 0 <= args.diagnostic_refill_rate <= 1:
        parser.error("--diagnostic-refill-rate must be between 0 and 1")
    if args.warm_up_days < 0:
        parser.error("--warm-up-days must be nonnegative")
    try:
        ai_flag_probabilities(args.ai_recall_sensitivity, args.ai_positive_rate,
                              args.radiologist_agreement_rate)
    except ValueError as error:
        parser.error(str(error))
    for option, value in (("--no-show-rate", args.no_show_rate),
                          ("--accept-rate", args.accept_rate),
                          ("--ai-recall-sensitivity", args.ai_recall_sensitivity)):
        if not 0 <= value <= 1:
            parser.error(f"{option} must be between 0 and 1")
    if not np.isfinite(args.end_hour) or args.end_hour <= 0:
        parser.error("--end-hour must be a positive finite number")

    scenario, resource_count = staffing_selection(args)
    def output_paths(site):
        site_dir = site_output_dir(site, args.no_show_rate, args.no_show_model)
        results_dirs = {
            "baseline": matched_schedule_output_dir(
                site_dir, "standard", service_sd_multiplier=args.service_sd_multiplier,
            ),
            "1ss": matched_schedule_output_dir(
                site_dir, scenario, resource_count, service_sd_multiplier=args.service_sd_multiplier,
            ),
        }
        if args.task in {"simulated-visits", "screening-recalls", "baseline-patient-volume-cv", "rvu-warmup"}:
            workflows = ("baseline",)
        elif args.task in {"ai-false-positives", "second-visits-avoided", "days-saved"}:
            workflows = ("1ss",)
        else:
            workflows = ("baseline", "1ss")
        return [
            workflow_output_dir(
                results_dirs[workflow], workflow, args.accept_rate, args.ai_recall_sensitivity,
                args.ai_positive_rate, args.radiologist_agreement_rate, args.diagnostic_refill_rate,
            ) / f"output_temp_{workflow}"
            for workflow in workflows
        ]

    selected_sites = sites if args.site == "all" else [args.site]
    paths_by_site = {site: output_paths(site) for site in selected_sites}
    missing = [str(path) for paths in paths_by_site.values() for path in paths if not path.is_dir()]
    if missing:
        parser.error("Missing simulation output: " + ", ".join(missing))

    try:
        if args.task == "rvu-warmup":
            baseline_folders = {site: paths[0] for site, paths in paths_by_site.items()}
            no_show_folder = "historical_no_show" if args.no_show_model == "historical" else f"no_show_{args.no_show_rate}"
            destination = PROJECT_DIR / "output" / "Results" / (
                f"deferred_followups_warmup_{no_show_folder}_{args.site}_days_{args.warm_up_days}.png"
            )
            plot_deferred_followups_warmup(baseline_folders, destination, warm_up_days=args.warm_up_days)
            raise SystemExit(0)

        end_day = args.warm_up_days + ANALYSIS_DAYS - 1
        print(f"Analysis window: simulation days {args.warm_up_days}-{end_day} (inclusive)")
        if args.task == "waiting-time" and args.site == "all":
            for site, paths in paths_by_site.items():
                print(f"{site}:")
                compare_waiting_time(
                    *paths, site=site, end_hour=args.end_hour, warm_up_days=args.warm_up_days,
                )
            raise SystemExit(0)
        if args.task == "days-saved":
            values = {
                site: compare_days_saved(
                    paths[0], site=site, end_hour=args.end_hour, warm_up_days=args.warm_up_days,
                )
                for site, paths in paths_by_site.items()
            }
            if args.site == "all":
                values["All five sites"] = tuple(map(sum, zip(*values.values())))
            report = pd.DataFrame.from_dict(
                values, orient="index",
                columns=["Total days saved", "Eligible recalled patients", "Completed same-day workups"],
            )
            eligible = report["Eligible recalled patients"].replace(0, np.nan)
            report["Mean days saved per recalled patient"] = report["Total days saved"] / eligible
            report.index.name = "Site"
            print(f"Simulation days saved relative to linked appointments (acceptance: {args.accept_rate:.0%})")
            print(report.to_string(na_rep="-", float_format=lambda value: f"{value:.2f}"))
            raise SystemExit(0)

        if args.task == "baseline-patient-volume-cv":
            report = pd.DataFrame.from_dict({
                site: baseline_patient_volume_cv(
                    paths[0], site, args.end_hour, warm_up_days=args.warm_up_days,
                )
                for site, paths in paths_by_site.items()
            }, orient="index")
            report.index.name = "Site"
            print(f"Baseline patient volume CV (exit cutoff: {args.end_hour:g} hours; includes no-shows)")
            print(report.to_string(na_rep="-", float_format=lambda value: f"{value:.4f}"))
            raise SystemExit(0)

        if args.task == "screening-recalls":
            recalls = {
                site: count_screening_recalls(paths[0], site, warm_up_days=args.warm_up_days)
                for site, paths in paths_by_site.items()
            }
            breakdown = ", ".join(f"{site.replace('_', ' ')}: {count:,}" for site, count in recalls.items())
            print(
                f"Assuming an {BASELINE_RECALL_RATE:.0%} recall rate, {sum(recalls.values()):,} patients "
                f"required diagnostic breast imaging following screening mammography ({breakdown})."
            )
            raise SystemExit(0)

        if args.task == "simulated-visits":
            site_counts = [
                report_simulated_visits(paths[0], site, warm_up_days=args.warm_up_days)
                for site, paths in paths_by_site.items()
            ]
            if args.site == "all":
                total, mean_daily = map(sum, zip(*site_counts))
                print(f"All five sites: {total:,} simulated visits")
                print(f"  {mean_daily:,.2f} scheduled visits/day; "
                      f"{mean_daily * 260:,.0f} estimated visits/year (260 workdays)")
            raise SystemExit(0)

        if args.task in {"exam-volume-by-type", "rvu-by-type"}:
            reports = {}
            for site, paths in paths_by_site.items():
                print(f"{site}:")
                reports[site] = tasks[args.task](
                    *paths, site=site, end_hour=args.end_hour, warm_up_days=args.warm_up_days,
                )
            report = pd.concat(reports, names=["Site"]).reset_index()
            output_root = PROJECT_DIR / "output"
            scenario_parts = paths[1].parent.relative_to(output_root).parts
            scenario_parts = tuple(args.site if part == site else part for part in scenario_parts)
            filename = "_".join((
                args.task.replace("-", "_"), *scenario_parts,
                f"end_{args.end_hour:g}", f"warmup_{args.warm_up_days}",
            )) + ".xlsx"
            destination = output_root / "Results" / filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                sheet_name = "Exams per day by type" if args.task == "exam-volume-by-type" else "RVU per day"
                p_columns = [column for column in ("Wilcoxon p", "Holm p") if column in report.columns]
                export = report.round(2)
                for column in p_columns:
                    export[column] = report[column]
                if args.task == "exam-volume-by-type":
                    with pd.ExcelWriter(destination) as writer:
                        report.round(3).to_excel(writer, sheet_name=sheet_name, index=False)
                        sheet = writer.sheets[sheet_name]
                        if writer.engine == "xlsxwriter":
                            decimals = writer.book.add_format({"num_format": "0.000"})
                            sheet.set_column(2, 4, None, decimals)
                        else:
                            for row in sheet.iter_rows(min_row=2, min_col=3, max_col=5):
                                for cell in row:
                                    cell.number_format = "0.000"
                else:
                    export.to_excel(destination, sheet_name=sheet_name, index=False)
            except ImportError:
                parser.error("Excel export requires openpyxl or XlsxWriter in this Python environment.")
            print(f"Saved {args.task} table: {destination}")
            raise SystemExit(0)

        if args.site == "all":
            total = 0.0
            for site, paths in paths_by_site.items():
                print(f"{site}:")
                total += report_second_visits_avoided(
                    paths[0], site, args.end_hour, warm_up_days=args.warm_up_days,
                )
            print(f"All five sites: {total:.2f} patients saved a second clinic visit/day")
            print(f"All five sites: {total * 260:.2f} patients saved a second clinic visit/year (260 workdays)")
            raise SystemExit(0)

        paths = paths_by_site[args.site]
        report = tasks[args.task](
            *paths, site=args.site, end_hour=args.end_hour, warm_up_days=args.warm_up_days,
        )
        if args.task == "length-of-stay":
            output_root = PROJECT_DIR / "output"
            scenario_parts = paths[1].parent.relative_to(output_root).parts
            filename = "_".join((
                "length_of_stay", *scenario_parts,
                f"end_{args.end_hour:g}", f"warmup_{args.warm_up_days}",
            )) + ".xlsx"
            destination = output_root / "Results" / filename
            destination.parent.mkdir(parents=True, exist_ok=True)
            try:
                p_column = "Paired Wilcoxon p-value"
                export = report.round(2)
                export[p_column] = report[p_column]
                export.to_excel(destination, sheet_name="Length of stay")
            except ImportError:
                parser.error("Excel export requires openpyxl or XlsxWriter in this Python environment.")
            print(f"Saved length-of-stay table: {destination}")
    except ValueError as error:
        parser.error(str(error))
