"""Paired physics trials for generated worlds and complete surface deployments."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from itertools import product
from math import prod, sqrt
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import numpy as np

from .bodies import resolve_body
from .design import Design, Requirements, check_keys, number, parse
from .fleet import PALETTE, SIZES, Fleet, Rover
from .planning import SCHEMA, deployment
from .provenance import provenance, terrain_digest
from .sites import mission_world
from .sun import direction
from .terrain import KINDS

STUDY = "roverluna.study.v1"
RESULT = "roverluna.results.v1"


def interval(value, key, low, high):
    pair = value if isinstance(value, list) else [value, value]
    if len(pair) != 2:
        raise ValueError(f"{key} needs one number or [minimum, maximum]")
    a = number(pair[0], key, low, high)
    return a, number(pair[1], key, a, high)


@dataclass
class Case:
    world: object
    starts: np.ndarray
    counts: list
    inputs: dict
    planned: bool
    body: object = None

    def simulate(self, policy, design):
        import torch

        from .mission import Mission

        c = self.inputs
        sun = direction(np.degrees(self.starts[0, 2]) + 140, c["sun_elevation"])
        options = dict(design=design, sun=sun, soc=c["charge"], deadline_s=c["seconds"], body=self.body)
        if self.planned:
            site = SimpleNamespace(world=self.world, seed=c["seed"], tube=self.world.hole > 0.5, body=self.body)
            rovers = [Rover(x, y, color, design.roverlings or count)
                      for (x, y, _), count, color in zip(self.starts, self.counts, PALETTE)]
            fleet = Fleet(site, rovers, policy, **options)
            teams = fleet.missions
        else:
            fleet = None
            teams = [Mission([self.world], self.starts, policy, self.counts[0], seed=c["seed"], **options)]
        for m in teams:
            rng = torch.Generator(m.dev).manual_seed(c["seed"])
            m.sim.set_soil(spread=c["soil_spread"], rng=rng)
        return fleet, teams


class Study:
    def __init__(self, spec):
        check_keys(spec, ("schema", "plan", "body", "seed", "trials", "terrain", "size", "seconds", "difficulty",
                          "sun_elevation", "charge", "soil_spread", "failure", "requirements", "designs"), "study")
        if spec.get("schema") != STUDY:
            raise ValueError(f"Expected {STUDY} or an exported surface plan")
        self.spec = spec
        self.body = resolve_body(spec.get("body", "moon"))
        self.trials = number(spec.get("trials", 1), "trials", 1, 10000, True)
        self.seed = number(spec.get("seed", 17), "seed", 0, 2**31 - 500000, True)
        self.plan = spec.get("plan")
        if self.plan is not None:
            if {"size", "difficulty", "terrain", "seconds"} & spec.keys():
                raise ValueError("Plan supplies terrain, size, difficulty and duration")
            self.world, self.starts = deployment(self.plan)
            self.counts = [r["count"] for r in self.plan["carriers"]]
            self.terrain = self.plan["site"]["terrain"]
            self.seconds = self.plan["duration_s"]
        else:
            self.terrain, self.size = spec.get("terrain", "surface"), spec.get("size", 64)
            if self.terrain not in KINDS or type(self.size) is not int or self.size not in SIZES or ("cave" in self.terrain and self.size < 48):
                raise ValueError("Invalid terrain or map size")
            self.seconds = number(spec.get("seconds", 180), "seconds", 1, 86400, True)
            self.counts = [4]
        self.ranges = dict(charge=interval(spec.get("charge", 1), "charge", 0, 1),
                           sun_elevation=interval(spec.get("sun_elevation", 12), "sun_elevation", -90, 90))
        if self.plan is None:
            self.ranges["difficulty"] = interval(spec.get("difficulty", 0.4), "difficulty", 0, 1)
        self.spread = number(spec.get("soil_spread", 0), "soil_spread", 0, 0.9)
        self.requirements = parse(Requirements, spec.get("requirements", {}))
        if self.requirements.cave_pct and "cave" not in self.terrain:
            raise ValueError("A cave target requires cave terrain")
        region = self.requirements.science
        size = self.world.size if self.plan else self.size
        if region and (max(region["x_m"], region["y_m"]) >= size or
                       (region["layer"] == "cave" and "cave" not in self.terrain)):
            raise ValueError("Science target outside the map or on an absent layer")
        designs = spec.get("designs", [{}])
        if not isinstance(designs, list) or not designs:
            raise ValueError("Expected one or more designs")
        self.designs = [parse(Design, d) for d in designs]
        if len({d.name for d in self.designs}) != len(designs):
            raise ValueError("Design names must be unique")
        if any(d.recall_s > self.seconds for d in self.designs):
            raise ValueError("Recall exceeds duration")
        self.failure = spec.get("failure")
        if self.failure is not None:
            f = self.failure
            check_keys(f, ("carrier", "scout", "at_s"), "failure")
            carrier = number(f.get("carrier"), "carrier", 1, len(self.counts), True)
            number(f.get("scout"), "scout", 1, min(d.roverlings or self.counts[carrier - 1] for d in self.designs), True)
            number(f.get("at_s"), "at_s", 0, self.seconds - 1, True)

    def case(self, trial):
        seed = self.seed + trial - 1
        rng = np.random.default_rng(seed)
        c = dict(seed=seed, seconds=self.seconds, soil_spread=self.spread, terrain=self.terrain, body=self.body.id,
                 **{k: rng.uniform(*r) for k, r in self.ranges.items()})
        if self.plan is not None:
            w, starts = self.world, self.starts
        else:
            w, start = mission_world(self.terrain, seed, c["difficulty"], self.size, body=self.body)
            starts = np.array([start])
        c.update(world=w.name, terrain_sha256=terrain_digest(w), starts=starts.tolist(), size_m=w.size)
        return Case(w, starts, self.counts, c, self.plan is not None, body=self.body)


def expand_sweep(data):
    """Materialize a bounded design grid so results remain ordinary, replayable studies."""
    spec = data.copy()
    axes = spec.pop("sweep")
    base = spec.get("designs", [{}])
    if not isinstance(base, list) or len(base) != 1 or not isinstance(base[0], dict):
        raise ValueError("A sweep takes one base design")
    if not isinstance(axes, dict) or not axes or "name" in axes or any(
            not isinstance(v, list) or not v for v in axes.values()):
        raise ValueError("Expected sweep fields with non-empty arrays of design values, excluding name")
    if prod(map(len, axes.values())) > 256:
        raise ValueError("A sweep can expand to at most 256 designs")
    variants = []
    for values in product(*axes.values()):
        settings = dict(zip(axes, values))
        design = parse(Design, {**base[0], **settings})
        label = ", ".join(f"{k}={v}" for k, v in settings.items())
        variants.append(dict(asdict(design), name=f"{design.name} · {label}"))
    return dict(spec, designs=variants)


def read_study(data):
    if isinstance(data, dict) and data.get("schema") == SCHEMA:
        plan = {k: v for k, v in data.items() if k not in ("preview", "study")}
        options = data.get("study", {})
        check_keys(options, ("trials", "seed", "body", "requirements", "designs", "failure", "charge",
                             "soil_spread", "sun_elevation"), "planner study")
        data = dict(schema=STUDY, plan=plan, **options)
    if isinstance(data, dict) and "sweep" in data:
        data = expand_sweep(data)
    return Study(data)


def outcome(teams, req):
    import torch

    from .coverage import Delivery
    from .mission import CHARGE_RADIUS, EXPLORE

    scores = Delivery.scores([m.delivery for m in teams], req.science)
    metrics = {key: float(v[0]) if torch.isfinite(v[0]) else None for key, v in scores.items()}
    metrics.setdefault("science_pct", None)
    scouts, returning, losses, blackouts = 0, 0, Counter(), []
    reserves = []
    for m in teams:
        p = m.sim.pose()[0][0]
        home = ((p[1:, :2] - p[0, :2]).norm(dim=-1) <= CHARGE_RADIUS) & ((p[1:, 2] - p[0, 2]).abs() < 1.5)
        alive = ~m.lost
        returning += int((alive & home).sum())
        reserves.extend(m.power.soc[0, 1:][alive].tolist())
        blackouts.extend(m.radio_loss.tolist())
        scouts += m.K
        for disabled, tipped, dead in zip(m.disabled.tolist(), m.tipped.tolist(), m.power.dead[0, 1:].tolist()):
            if disabled or tipped or dead:
                losses["disabled" if disabled else "tipped" if tipped else "power"] += 1
    metrics.update(scouts=scouts, losses=sum(losses.values()), loss_causes=dict(losses), home=returning,
                   reserve_pct=100 * min(reserves, default=0), mean_offline_s=sum(blackouts) / scouts)
    failures = []
    if any(int(m.phase[0]) != EXPLORE for m in teams):
        failures.append("deployment incomplete")
    if any(bool(m.power.dead[0, 0]) for m in teams):
        failures.append("carrier power")
    for field, target in (("recovered_pct", req.recovered_pct), ("verified_pct", req.verified_pct),
                          ("recovered_cave_pct", req.cave_pct), ("reserve_pct", req.reserve_pct)):
        if target and (metrics[field] is None or metrics[field] < target):
            failures.append(field)
    if req.science:
        if metrics["science_pct"] is None:
            failures.append("no reachable science target")
        elif metrics["science_pct"] < req.science["min_pct"]:
            failures.append("science_pct")
    if metrics["losses"] > req.max_losses:
        failures.append("loss limit")
    if req.return_home and returning < scouts - metrics["losses"]:
        failures.append("return")
    return dict(**metrics, success=not failures, failures=failures)


def run_trial(case, study, design, policy, recorder):
    fleet, teams = case.simulate(policy, design)
    m0 = teams[0]
    region = study.requirements.science
    if region:
        import torch

        for m in teams:
            point = torch.tensor([region["x_m"], region["y_m"]], device=m.dev, dtype=torch.float32)
            m.hint = torch.cat((m.hint, point.expand(m.K, 1, 2)), dim=1)
    dt = m0.sim.control_dt
    steps = round(study.seconds / dt)
    f = study.failure
    for tick in range(steps):
        if f and tick == round(f["at_s"] / dt):
            teams[f["carrier"] - 1].disabled[f["scout"] - 1] = True
        for m in teams:
            m.recall = (steps - tick) * dt <= design.recall_s
        if fleet:
            fleet.step()
        else:
            m0.step()
        if tick == steps - 1:
            if fleet:
                fleet._share()
            else:
                m0._radio()
        recorder.capture(teams, fleet)
    observations = [dict(team=i, **event) for i, m in enumerate(teams, 1) for event in m.notes.events]
    return dict(observations=sorted(observations, key=lambda note: note["time_s"]), metrics=outcome(teams, study.requirements), device=str(m0.dev),
                science=region, soil=m0.sim.soil[0].tolist(), scout_mass_kg=float(m0.sim.masses[1]),
                sun_vector=m0.power.sun[0].tolist(), control_dt=dt, events=recorder.events)


def wilson(hits, n):
    """95% Wilson score interval, in percent."""
    z = 1.95996398454
    p = hits / n
    center, half = p + z*z/(2*n), z*sqrt((p*(1-p) + z*z/(4*n))/n)
    return [max(0, 100 * (center - half) / (1 + z*z/n)), min(100, 100 * (center + half) / (1 + z*z/n))]


def paired_effect(left, right):
    """Exact two-sided McNemar test on discordant mission outcomes."""
    from scipy.stats import binomtest

    pairs = list(zip(left, right, strict=True))
    wins = sum(b["success"] and not a["success"] for a, b in pairs)
    setbacks = sum(a["success"] and not b["success"] for a, b in pairs)
    discordant = wins + setbacks
    return dict(median_paired_gain_pp=median(b["recovered_pct"] - a["recovered_pct"] for a, b in pairs),
                success_change_pp=100 * (wins - setbacks) / len(pairs), wins=wins, setbacks=setbacks,
                mcnemar_exact_p=binomtest(wins, discordant).pvalue if discordant else 1.0)


def compare(rows):
    by_design = {}
    for row in rows:
        by_design.setdefault(row["design"], {})[row["trial"]] = row["metrics"]
    baseline = next(iter(by_design.values()))
    results = []
    for name, trials in by_design.items():
        values, n = list(trials.values()), len(trials)
        hits = sum(v["success"] for v in values)
        medians = {}
        for k in ("science_pct", "observed_pct", "recovered_pct", "recovered_cave_pct", "verified_pct", "reserve_pct", "recovered_m2", "mean_offline_s"):
            valid = [v[k] for v in values if v.get(k) is not None]
            medians[k] = median(valid) if valid else None
        results.append(dict(name=name, trials=n, successes=hits, success_pct=100*hits/n, interval95_pct=wilson(hits, n),
                            any_loss_pct=100*sum(v["losses"] > 0 for v in values)/n, median=medians,
                            **paired_effect((baseline[i] for i in trials), values),
                            misses=dict(Counter(f for v in values for f in v["failures"])),
                            losses=dict(sum((Counter(v["loss_causes"]) for v in values), Counter()))))
    return results


def leaders(comparison):
    """Screen feasible alternatives without silently assigning a price to a scout."""
    best = max(r["successes"] for r in comparison)
    if not best:
        return []
    candidates = [r for r in comparison if r["successes"] == best]
    risk = min(r["any_loss_pct"] for r in candidates)
    return [r["name"] for r in candidates if r["any_loss_pct"] == risk]


@dataclass
class Selection:
    study: Study
    trials: range
    designs: list[Design]
    prior: dict
    previous: dict | None

    @property
    def runs(self):
        return len(self.trials) * len(self.designs)


def prepare(data, trial=None, design=None):
    """Apply the same validation and filters to preflight, execution and reruns."""
    prior, previous = {}, None
    if isinstance(data, dict) and data.get("schema") == RESULT:
        previous = data.get("provenance")
        try:
            prior = {(r["trial"], r["design"]): r for r in data["runs"]}
            for row in prior.values():
                if not isinstance(row["trace_sha256"], str) or not isinstance(row["metrics"], dict):
                    raise TypeError("Malformed results manifest")
                number(row["metrics"]["recovered_pct"], "recovered_pct", 0, 100)
            data = data["study"]
        except (TypeError, KeyError) as e:
            raise ValueError("Malformed results manifest") from e
    study = read_study(data)
    trials = range(1, study.trials + 1)
    if trial is not None:
        number(trial, "trial", 1, study.trials, True)
        trials = range(trial, trial + 1)
    designs = [d for d in study.designs if design is None or design == d.name]
    if not designs:
        raise ValueError("No design matches --design")
    return Selection(study, trials, designs, prior, previous)


def execute(args):
    """Entry point for the local planner."""
    selection = prepare(json.loads(Path(args.file).read_text()), args.trial, args.design)

    out = Path(args.out) if args.out else Path("runs") / datetime.now().strftime("study-%Y%m%d-%H%M%S-%f")
    return simulate(selection, args.policy, out, sensors_enabled=args.sensors, headless=getattr(args, "headless", False))


def simulate(selection, policy_path, out, *, sensors_enabled=False, headless=False, batch_id=None):
    import gzip
    from contextlib import nullcontext

    import torch
    import warp as wp

    from .ppo import load
    from .report import Recorder, index

    study, designs = selection.study, selection.designs
    if not wp.is_cuda_available():
        torch.set_num_threads(1)
    policy = load(policy_path, "cuda:0" if wp.is_cuda_available() else "cpu")
    if policy.explore and not getattr(policy, "frontier", False):
        raise ValueError("Study requires a navigation policy")
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"Choose an empty output directory to preserve earlier trials: {out}")
    out.mkdir(exist_ok=True, parents=True)
    spec = dict(study.spec, seed=study.seed, trials=study.trials, requirements=asdict(study.requirements),
                designs=[asdict(d) for d in study.designs])
    rows = []
    report = dict(schema=RESULT, study=spec, provenance=provenance(policy_path), runs=rows,
                  experiment_id=out.name, batch_id=batch_id, started_at=datetime.now(UTC).isoformat(),
                  expected_runs=selection.runs, status="partial", headless=headless)
    if selection.previous:
        report["previous_provenance"] = selection.previous
    print(f"Writing {out}", flush=True)
    for trial in selection.trials:
        case = study.case(trial)
        for i, design in enumerate(designs, 1):
            print(f"Trial {trial} · {design.name} · {case.world.name}", flush=True)
            name = f"trial-{trial:04d}-{i}"
            sensors = name + ".jsonl.gz" if sensors_enabled else None
            with (gzip.open(out / sensors, "wt", compresslevel=2) if sensors else nullcontext()) as stream:
                recorder = Recorder(stream, replay=not headless)
                result = run_trial(case, study, design, policy, recorder)
            row = dict(trial=trial, design=design.name, inputs=case.inputs, trace_sha256=recorder.digest.hexdigest(),
                       replay=None if headless else name + ".html", sensors=sensors, **result)
            if old := selection.prior.get((trial, design.name)):
                row["matches_previous_trace"] = old["trace_sha256"] == row["trace_sha256"]
                row["previous_metrics"] = old["metrics"]
                print("Trace matched" if row["matches_previous_trace"] else "Trace changed")
            if not headless:
                recorder.write(out / row["replay"], case.world, row)
            rows.append(row)
            m = row["metrics"]
            print(f"  {m['recovered_pct']:.2f}% recovered · " + (", ".join(m["failures"]) or "passed"), flush=True)
        report["comparison"] = compare(rows)
        report["leaders"] = leaders(report["comparison"])
        if len(rows) == selection.runs:
            report["status"] = "completed"
        temp = out / "results.tmp"
        temp.write_text(json.dumps(report, indent=2, allow_nan=False))
        temp.replace(out / "results.json")
        if not headless:
            index(out / "index.html", report)
    for r in report["comparison"]:
        print(f"{r['name']} · {r['successes']}/{r['trials']} passed · median paired change {r['median_paired_gain_pp']:+.2f} pp")
    if not headless:
        print("Open", (out / "index.html").resolve().as_uri())
    return report
