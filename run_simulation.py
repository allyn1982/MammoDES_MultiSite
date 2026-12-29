import argparse
import math
import sys
from functools import partial
from pathlib import Path
from typing import NamedTuple

import pandas as pd
import simpy
from numpy.random import default_rng

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import clinic_wf_1ss, clinic_wf_no_1ss
from params import exam_type_prob, load_no_show_rates, recall_diagnostic_type
from resources import MammoClinic, MammoClinic_1SS
from utils import compute_durations


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "output"
DEFAULT_NO_SHOW_RATE = 0.10
NO_SHOW_MODELS = ("flat", "historical")
DEFAULT_ACCEPT_RATE = 1.0
DEFAULT_AI_RECALL_SENSITIVITY = 1.0
MATCHED_SCHEDULE_DIR = "matched_schedule"
SEEDS = (826, 164, 715, 433, 349, 42, 1234, 2024, 0, 999)
RSS_DISTRIBUTION = (0.44, 0.28, 0.28)

SCENARIO_RESOURCE = {
    "standard": None,
    "add-radiologist": "num_radiologist",
    "add-mammo": "num_scanner",
    "add-us": "num_us_machine",
}
# Both workflows use the same RSS-specific recall probabilities.
RECALL_RATES = (0.06, 0.12, 0.18)
BASELINE_RECALL_RATE = sum(share * rate for share, rate in zip(RSS_DISTRIBUTION, RECALL_RATES))
WORKFLOWS = ("baseline", "1ss")

STAFFING_BY_SITE = {
    "Site_1": {
        "num_checkin_staff": 3,
        "num_public_wait_room": 20,
        "num_consent_staff": 1,
        "num_change_room": 3,
        "num_gowned_wait_room": 5,
        "num_scanner": 3,
        "num_us_machine": 2,
        "num_radiologist": 4,
        "num_radiologist_same_day": 0,
    },
    "Site_2": {
        "num_checkin_staff": 4,
        "num_public_wait_room": 20,
        "num_consent_staff": 1,
        "num_change_room": 3,
        "num_gowned_wait_room": 5,
        "num_scanner": 3,
        "num_us_machine": 4,
        "num_radiologist": 2,
        "num_radiologist_same_day": 0,
    },
    "Site_3":{
        "num_checkin_staff": 3,
        "num_public_wait_room": 20,
        "num_consent_staff": 1,
        "num_change_room": 2,
        "num_gowned_wait_room": 0,
        "num_scanner": 3,
        "num_us_machine": 1,
        "num_radiologist": 2,
        "num_radiologist_same_day": 0,
    },
    "Site_4": {
        "num_checkin_staff": 2,
        "num_public_wait_room": 20,
        "num_consent_staff": 1,
        "num_change_room": 2,
        "num_gowned_wait_room": 5,
        "num_scanner": 2,
        "num_us_machine": 2,
        "num_radiologist": 2,
        "num_radiologist_same_day": 0,
    },
    "Site_5": {
        "num_checkin_staff": 3,
        "num_public_wait_room": 20,
        "num_consent_staff": 1,
        "num_change_room": 3,
        "num_gowned_wait_room": 0,
        "num_scanner": 1,
        "num_us_machine": 1,
        "num_radiologist": 2,
        "num_radiologist_same_day": 0,
        }
}


class PlannedVisit(NamedTuple):
    arrival: float
    exam_draw: float
    attendance_draw: float
    exam_type: str
    rss: int
    recalled: bool
    no_show_rate: float
    ai_recall_draw: float
    supplemental_recall: bool = False

    @property
    def will_attend(self):
        return self.attendance_draw >= self.no_show_rate


class RecallLink(NamedTuple):
    target_day: int
    day: int
    slot: int
    visit: PlannedVisit


DIAGNOSTIC_TYPES = {"dx mammo us", "dx mammo", "dx us"}
ARRIVAL_STOP = 9.5


def site_hourly_rates(site):
    rates = pd.read_csv(DATA_DIR / f"num_pt_per_hour_{site}.csv")["avg"].tolist()
    rates[-1] *= 2
    return rates


def arrival_times(rng, hourly_rates):
    for hour, rate in enumerate(hourly_rates):
        hour_end = min(hour + 1, ARRIVAL_STOP)
        if hour >= hour_end:
            break
        if rate <= 0:
            continue
        arrival = float(hour) + rng.exponential(1.0 / rate)
        while arrival < hour_end:
            yield arrival
            arrival += rng.exponential(1.0 / rate)


def build_schedule(site, seed, days, no_show_rate, *, no_show_model="flat", recall_rate=None):
    """Build the shared schedule, then apply an optional 1SS recall target."""
    if no_show_model not in NO_SHOW_MODELS:
        raise ValueError(f"Unknown no-show model: {no_show_model!r}")
    if not 0 <= no_show_rate <= 1:
        raise ValueError("no_show_rate must be between 0 and 1")
    historical_rates = load_no_show_rates(site) if no_show_model == "historical" else {}
    rates = site_hourly_rates(site)
    mix = [list(exam_type_prob(hour + 0.5, site=site).items()) for hour in range(10)]
    rss_edges = (RSS_DISTRIBUTION[0], sum(RSS_DISTRIBUTION[:2]))
    visits_by_day = []
    open_diagnostic_slots = []

    # Plan beyond the last simulated day to preserve the follow-up horizon.
    for day in range(days + 60):
        arrivals = default_rng([seed, day, 1])
        appointments = default_rng([seed, day, 2])
        ai_flags = default_rng([seed, day, 5])
        visits = []
        available = {exam_type: [] for exam_type in DIAGNOSTIC_TYPES}
        for slot, arrival in enumerate(arrival_times(arrivals, rates), 1):
            exam_draw, attendance, rss_draw, recall_draw = appointments.random(4)
            running_total = 0.0
            for exam_type, probability in mix[math.floor(arrival)]:
                running_total += probability
                if exam_draw <= running_total:
                    break
            attendance_rate = no_show_rate
            if no_show_model == "historical":
                attendance_rate = historical_rates.get((math.floor(arrival) + 7, exam_type), 0.0)
            rss = 1 + int(rss_draw > rss_edges[0]) + int(rss_draw > rss_edges[1])
            recalled = (
                exam_type == "screen" and attendance >= attendance_rate
                and recall_draw <= RECALL_RATES[rss - 1]
            )
            visit = PlannedVisit(
                arrival, exam_draw, attendance, exam_type, rss, recalled,
                attendance_rate, ai_flags.random(),
            )
            visits.append(visit)
            if exam_type in DIAGNOSTIC_TYPES:
                available[exam_type].append(slot)
        visits_by_day.append(visits)
        open_diagnostic_slots.append(available)

    links = {}
    linked_slots = {}
    recall_rng = default_rng([seed, 3])
    diagnostic_type_rng = default_rng([seed, 8])
    for day, visits in enumerate(visits_by_day[:days]):
        for slot, visit in enumerate(visits, 1):
            if visit.recalled:
                target_day = day + max(1, int(recall_rng.normal(20, 4)))
                exam_type = recall_diagnostic_type(diagnostic_type_rng.random())
                for followup_day in range(target_day, len(visits_by_day)):
                    available = open_diagnostic_slots[followup_day][exam_type]
                    if available:
                        followup_slot = available.pop(int(recall_rng.integers(len(available))))
                        followup = visits_by_day[followup_day][followup_slot - 1]
                        links[day, slot] = RecallLink(target_day, followup_day, followup_slot, followup)
                        linked_slots.setdefault(followup_day, set()).add(followup_slot)
                        break
                else:
                    raise ValueError(
                        f"{site}: no available {exam_type} recall slot on or after day {target_day + 1}"
                    )

    if recall_rate is not None:
        apply_1ss_recall_rate(visits_by_day, links, linked_slots, days, seed, recall_rate)
    return visits_by_day, links, linked_slots


def apply_1ss_recall_rate(visits_by_day, links, linked_slots, days, seed, recall_rate):
    """Keep shared recalls paired and add diagnostic demand for newly recalled screens."""
    if recall_rate == BASELINE_RECALL_RATE:
        return

    diagnostic_templates = [
        [visit for visit in visits if visit.exam_type in DIAGNOSTIC_TYPES]
        for visits in visits_by_day
    ]
    fallback_templates = {exam_type: [] for exam_type in DIAGNOSTIC_TYPES}
    for templates in diagnostic_templates:
        for template in templates:
            fallback_templates[template.exam_type].append(template)
    original_day_sizes = [len(visits) for visits in visits_by_day[:days]]

    for day, size in enumerate(original_day_sizes):
        for slot in range(1, size + 1):
            visit = visits_by_day[day][slot - 1]
            if visit is None or visit.exam_type != "screen" or not visit.will_attend:
                continue
            rng = default_rng([seed, day, 7, slot])
            if recall_rate < BASELINE_RECALL_RATE:
                recalled = visit.recalled and rng.random() < recall_rate / BASELINE_RECALL_RATE
            else:
                additional_rate = (recall_rate - BASELINE_RECALL_RATE) / (1 - BASELINE_RECALL_RATE)
                recalled = visit.recalled or rng.random() < additional_rate
            if recalled == visit.recalled:
                continue

            key = (day, slot)
            visits_by_day[day][slot - 1] = visit._replace(recalled=recalled)
            if not recalled:
                old_link = links.pop(key, None)
                if old_link is not None:
                    visits_by_day[old_link.day][old_link.slot - 1] = None
                    linked_slots[old_link.day].remove(old_link.slot)
                continue

            target_day = day + max(1, int(rng.normal(20, 4)))
            exam_type = recall_diagnostic_type(default_rng([seed, day, 8, slot]).random())
            templates = [
                visit for visit in diagnostic_templates[target_day] if visit.exam_type == exam_type
            ] or fallback_templates[exam_type]
            if not templates:
                raise ValueError(f"The site has no {exam_type} appointment templates for added recalls")
            template = templates[int(rng.integers(len(templates)))]
            followup = template._replace(attendance_draw=rng.random(), supplemental_recall=True)
            followup_day = visits_by_day[target_day]
            followup_day.append(followup)
            followup_slot = len(followup_day)
            links[key] = RecallLink(target_day, target_day, followup_slot, followup)
            linked_slots.setdefault(target_day, set()).add(followup_slot)


def run_clinic(env, visits, links, day, schedule_exam, recall_slots):
    scheduled = ((patient, visit) for patient, visit in enumerate(visits, 1) if visit is not None)
    for patient, visit in sorted(scheduled, key=lambda item: item[1].arrival):
        yield env.timeout(visit.arrival - env.now)
        env.process(schedule_exam(
            patient=patient,
            recall_dx=patient in recall_slots,
            planned_visit=visit,
            planned_recall=links.get((day, patient)),
        ))
    if env.now < ARRIVAL_STOP:
        yield env.timeout(ARRIVAL_STOP - env.now)


def ai_flag_probabilities(sensitivity, positive_rate, agreement_rate):
    """Return flag probabilities for recalled and non-recalled screening visits."""
    if not 0 <= sensitivity <= 1:
        raise ValueError("AI recall sensitivity must be between 0 and 1")
    if positive_rate is None and agreement_rate is None:
        return sensitivity, None
    if positive_rate is None or agreement_rate is None:
        raise ValueError("Provide both --ai-positive-rate and --radiologist-agreement-rate")
    if sensitivity != DEFAULT_AI_RECALL_SENSITIVITY:
        raise ValueError("Choose AI recall sensitivity or the two-rate AI model")
    if not (0 <= positive_rate <= 1 and 0 <= agreement_rate <= 1):
        raise ValueError("AI-positive and radiologist-agreement rates must be between 0 and 1")

    confirmed = positive_rate * agreement_rate
    dismissed = positive_rate * (1 - agreement_rate)
    non_recall_rate = 1 - confirmed
    return 1.0, min(1.0, dismissed / non_recall_rate) if non_recall_rate else 0.0


def main(i, j, site, dx_info_dict=None, *, workflow="1ss", smart=False,
         accept_rate=DEFAULT_ACCEPT_RATE, agreement_rss_same_day_ai=False, no_show_rate=DEFAULT_NO_SHOW_RATE,
         output_dir=OUTPUT_DIR, daily_carryovers=None, scenario="standard", schedule=None, seed=None, no_show_model="flat",
         ai_recall_sensitivity=DEFAULT_AI_RECALL_SENSITIVITY, ai_positive_rate=None,
         radiologist_agreement_rate=None, diagnostic_refill_rate=0.0, resource_count=1,
         service_sd_multiplier=1):
    flag_recalled, flag_non_recalled = ai_flag_probabilities(
        ai_recall_sensitivity, ai_positive_rate, radiologist_agreement_rate,
    )
    if not 0 <= accept_rate <= 1:
        raise ValueError("accept_rate must be between 0 and 1")
    if no_show_rate is not None and not 0 <= no_show_rate <= 1:
        raise ValueError("no_show_rate must be between 0 and 1")
    if workflow not in WORKFLOWS:
        raise ValueError(f"Unknown workflow: {workflow!r}")
    if dx_info_dict is None:
        dx_info_dict = {}

    if smart or agreement_rss_same_day_ai:
        raise ValueError("Matched appointments require standard recall scheduling")
    if no_show_rate is None:
        no_show_rate = DEFAULT_NO_SHOW_RATE
    if seed is None:
        seed = SEEDS[j] if j < len(SEEDS) else j
    if schedule is None:
        recall_rate = (
            ai_positive_rate * radiologist_agreement_rate
            if workflow == "1ss" and ai_positive_rate is not None else None
        )
        schedule = build_schedule(
            site, seed, i + 1, no_show_rate, no_show_model=no_show_model, recall_rate=recall_rate,
        )
    visits_by_day, links, linked_slots = schedule

    rg = default_rng([seed, i, 4])
    staffing = STAFFING_BY_SITE[site].copy()
    resource = SCENARIO_RESOURCE[scenario]
    if resource is not None:
        staffing[resource] += resource_count
    env = simpy.Environment()

    exam_args = dict(
        env=env,
        rg=rg,
        i=i,
        site=site,
    )

    if workflow == "1ss":
        clinic = MammoClinic_1SS(env, rg=rg, rad_change=False, rad_change_2=False,
                                  service_sd_multiplier=service_sd_multiplier, **staffing)
        schedule_exam = partial(
            clinic_wf_1ss.get_exam_1ss,
            clinic=clinic,
            ai_on_dict=dict.fromkeys(range(7, 17), True),
            rad_change=False,
            rad_change_2=False,
            accept_rate=accept_rate,
            flag_recalled=flag_recalled,
            flag_non_recalled=flag_non_recalled,
            **exam_args,
        )
    else:
        staffing.pop("num_radiologist_same_day")
        clinic = MammoClinic(env, rg=rg, service_sd_multiplier=service_sd_multiplier, **staffing)
        schedule_exam = partial(clinic_wf_no_1ss.get_exam, clinic=clinic, **exam_args)

    recall_slots = dx_info_dict.get(i, ()) if workflow == "1ss" else linked_slots.get(i, ())
    visits = visits_by_day[i]
    refilled_slots = set()
    if workflow == "1ss" and diagnostic_refill_rate and recall_slots:
        visits = list(visits)
        for slot in sorted(recall_slots):
            visit = visits[slot - 1]
            if visit.supplemental_recall:
                continue
            refill_rng = default_rng([seed, i, 6, slot])
            if refill_rng.random() < diagnostic_refill_rate:
                visits[slot - 1] = visit._replace(attendance_draw=refill_rng.random())
                refilled_slots.add(slot)
        recall_slots = set(recall_slots) - refilled_slots
    env.process(run_clinic(env, visits, links, i, schedule_exam, recall_slots))
    env.run()

    patient_log = pd.DataFrame(clinic.timestamps_list)
    if workflow == "1ss" and diagnostic_refill_rate and not patient_log.empty:
        patient_log["diagnostic_refill"] = patient_log["patient_id"].isin(refilled_slots)
    if workflow == "1ss":
        dx_info_dict.pop(i, None)
        if not patient_log.empty:
            completed_same_day = patient_log[[
                "release_rad_dx_mammo_us_us_after_ai_ts",
                "release_rad_dx_mammo_after_ai_ts",
                "release_rad_dx_us_after_ai_ts",
            ]].notna().any(axis=1)
            for patient in patient_log.loc[completed_same_day, "patient_id"]:
                link = links[i, patient]
                dx_info_dict.setdefault(link.day, set()).add(link.slot)
                if daily_carryovers is not None and link.target_day < min(link.day, len(daily_carryovers)):
                    daily_carryovers[link.target_day] += 1

    if workflow == "baseline" and not patient_log.empty:
        patient_log = compute_durations(patient_log)

    log_dir = Path(output_dir) / f"output_temp_{workflow}" / f"log_{workflow}_{j}"
    log_dir.mkdir(parents=True, exist_ok=True)
    patient_log.to_csv(log_dir / f"clinic_patient_log_df_{workflow}_seed_{i}.csv", index=False)
    return env.now


def site_output_dir(site, no_show_rate, no_show_model="flat"):
    if no_show_model not in NO_SHOW_MODELS:
        raise ValueError(f"Unknown no-show model: {no_show_model!r}")
    folder = "historical_no_show" if no_show_model == "historical" else f"no_show_{no_show_rate}"
    output_dir = OUTPUT_DIR / folder
    return output_dir / site


def workflow_output_dir(output_dir, workflow, accept_rate,
                        ai_recall_sensitivity=DEFAULT_AI_RECALL_SENSITIVITY,
                        ai_positive_rate=None, radiologist_agreement_rate=None, diagnostic_refill_rate=0.0):
    if workflow == "1ss":
        if accept_rate != DEFAULT_ACCEPT_RATE:
            output_dir /= f"accept_{accept_rate}"
        if ai_positive_rate is not None:
            output_dir /= f"ai_positive_{ai_positive_rate}_agreement_{radiologist_agreement_rate}_total_recall"
        elif ai_recall_sensitivity != DEFAULT_AI_RECALL_SENSITIVITY:
            output_dir /= f"ai_recall_{ai_recall_sensitivity}"
        if diagnostic_refill_rate:
            output_dir /= f"diagnostic_refill_{diagnostic_refill_rate}"
    return output_dir


def add_staffing_arguments(parser):
    def positive_count(value):
        count = int(value)
        if count < 1:
            raise argparse.ArgumentTypeError("resource count must be a positive integer")
        return count

    group = parser.add_mutually_exclusive_group()
    group.add_argument("--scenario", choices=SCENARIO_RESOURCE, default="standard",
                       help="Use standard staffing or add one resource at the selected site.")
    for scenario, resource in SCENARIO_RESOURCE.items():
        if resource is not None:
            group.add_argument(
                f"--{scenario}", nargs="?", const=1,
                type=positive_count, metavar="COUNT",
                help=f"Number of additional {scenario[4:]} resources. Defaults to one when supplied.",
            )


def staffing_selection(args):
    for scenario, resource in SCENARIO_RESOURCE.items():
        if resource is not None:
            count = getattr(args, scenario.replace("-", "_"))
            if count is not None:
                return scenario, count
    return args.scenario, 1


def scenario_output_dir(output_dir, scenario, resource_count=1):
    if scenario not in SCENARIO_RESOURCE:
        raise ValueError(f"Unknown staffing scenario: {scenario!r}")
    output_dir = Path(output_dir)
    if not isinstance(resource_count, int) or resource_count < 1:
        raise ValueError("resource_count must be a positive integer")
    if scenario == "standard":
        return output_dir
    folder = scenario if resource_count == 1 else f"{scenario}_{resource_count}"
    return output_dir / folder


def matched_schedule_output_dir(output_dir, scenario, resource_count=1, *, service_sd_multiplier=1):
    schedule_dir = scenario_output_dir(output_dir, scenario, resource_count) / MATCHED_SCHEDULE_DIR
    if service_sd_multiplier != 1:
        schedule_dir /= f"service_sd_x{service_sd_multiplier}"
    return schedule_dir


def run_simulations(site="Site_1", *, workflows=("1ss", "baseline"),
                    repeat_time=500, seeds=SEEDS, no_show_rate=DEFAULT_NO_SHOW_RATE,
                    output_dir=None, scenario="standard", accept_rate=DEFAULT_ACCEPT_RATE,
                    no_show_model="flat", ai_recall_sensitivity=DEFAULT_AI_RECALL_SENSITIVITY,
                    ai_positive_rate=None, radiologist_agreement_rate=None, diagnostic_refill_rate=0.0, resource_count=1,
                    service_sd_multiplier=1):
    if not 0 <= diagnostic_refill_rate <= 1:
        raise ValueError("diagnostic_refill_rate must be between 0 and 1")
    ai_flag_probabilities(ai_recall_sensitivity, ai_positive_rate, radiologist_agreement_rate)
    if not 0 <= accept_rate <= 1:
        raise ValueError("accept_rate must be between 0 and 1")
    if no_show_rate is None:
        no_show_rate = DEFAULT_NO_SHOW_RATE
    if output_dir is None:
        output_dir = site_output_dir(site, no_show_rate, no_show_model)
    output_dir = matched_schedule_output_dir(
        output_dir, scenario, resource_count, service_sd_multiplier=service_sd_multiplier,
    )
    for workflow in workflows:
        recall_rate = (
            ai_positive_rate * radiologist_agreement_rate
            if workflow == "1ss" and ai_positive_rate is not None else None
        )
        workflow_dir = workflow_output_dir(
            output_dir, workflow, accept_rate, ai_recall_sensitivity,
            ai_positive_rate, radiologist_agreement_rate, diagnostic_refill_rate,
        )
        for j, seed in enumerate(seeds):
            schedule = build_schedule(
                site, seed, repeat_time, no_show_rate, no_show_model=no_show_model, recall_rate=recall_rate,
            )
            dx_info_dict = {}
            daily_carryovers = [0] * repeat_time
            for i in range(repeat_time):
                main(
                    i, j, site, dx_info_dict=dx_info_dict, workflow=workflow,
                    no_show_rate=no_show_rate, output_dir=workflow_dir, accept_rate=accept_rate,
                    daily_carryovers=daily_carryovers, scenario=scenario, schedule=schedule, seed=seed,
                    ai_recall_sensitivity=ai_recall_sensitivity,
                    ai_positive_rate=ai_positive_rate, radiologist_agreement_rate=radiologist_agreement_rate,
                    diagnostic_refill_rate=diagnostic_refill_rate, resource_count=resource_count,
                    service_sd_multiplier=service_sd_multiplier,
                )
            if workflow == "1ss":
                review_dir = workflow_dir / "cancellation_carryovers"
                review_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame({
                    "site": site,
                    "seed": seed,
                    "day": range(repeat_time),
                    "cancellations_carried_forward": daily_carryovers,
                }).to_csv(review_dir / f"{site}_run_{j}_carryovers.csv", index=False)
            print(f"{site} {workflow}, seed {seed}: {repeat_time} days completed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the clinic simulation.")
    parser.add_argument("--site", choices=STAFFING_BY_SITE, default="Site_1")
    parser.add_argument(
        "--workflow",
        choices=WORKFLOWS,
        required=True,
        help="Select the simulation workflow.",
    )
    parser.add_argument(
        "--no-show-rate",
        type=float,
        default=DEFAULT_NO_SHOW_RATE,
        help="No-show probability for flat mode, default 0.10. Historical missing entries use 0.",
    )
    add_staffing_arguments(parser)
    parser.add_argument(
        "--accept-rate", type=float, default=DEFAULT_ACCEPT_RATE,
        help="Same-day diagnostic exam acceptance probability for 1SS. Defaults to 1.0.",
    )
    parser.add_argument(
        "--no-show-model", choices=NO_SHOW_MODELS, default="flat",
        help="Use a flat probability or historical site, hour, and exam probabilities.",
    )
    parser.add_argument(
        "--ai-recall-sensitivity", type=float, default=DEFAULT_AI_RECALL_SENSITIVITY,
        help="Probability AI flags a screening recall for same-day workup. Defaults to 1.0.",
    )
    parser.add_argument("--ai-positive-rate", type=float, help="Share of screens flagged by AI.")
    parser.add_argument("--radiologist-agreement-rate", type=float,
                        help="Share of AI-positive screens confirmed for recall.")
    parser.add_argument("--diagnostic-refill-rate", type=float, default=0.0,
                        help="Probability of refilling a canceled diagnostic slot in 1SS with the same exam type.")
    parser.add_argument("--service-sd-multiplier", type=int, choices=(1, 2), default=1,
                        help="Double service-time standard deviations with 2.")
    args = parser.parse_args()
    if not 0 <= args.diagnostic_refill_rate <= 1:
        parser.error("--diagnostic-refill-rate must be between 0 and 1")
    if args.diagnostic_refill_rate and args.workflow != "1ss":
        parser.error("--diagnostic-refill-rate applies only to 1ss")
    try:
        ai_flag_probabilities(args.ai_recall_sensitivity, args.ai_positive_rate,
                              args.radiologist_agreement_rate)
    except ValueError as error:
        parser.error(str(error))
    if not 0 <= args.accept_rate <= 1:
        parser.error("--accept-rate must be between 0 and 1")
    rate = args.no_show_rate
    if not 0 <= rate <= 1:
        parser.error("--no-show-rate must be between 0 and 1")

    scenario, resource_count = staffing_selection(args)
    run_simulations(
        site=args.site,
        workflows=(args.workflow,),
        no_show_rate=rate,
        no_show_model=args.no_show_model,
        scenario=scenario,
        resource_count=resource_count,
        accept_rate=args.accept_rate,
        ai_recall_sensitivity=args.ai_recall_sensitivity,
        ai_positive_rate=args.ai_positive_rate,
        radiologist_agreement_rate=args.radiologist_agreement_rate,
        diagnostic_refill_rate=args.diagnostic_refill_rate,
        service_sd_multiplier=args.service_sd_multiplier,
    )
