"""Read-only queries over study folders, including older results.v1 manifests."""

import json
from pathlib import Path

from .design import Requirements, number, parse
from .experiments import reply
from .study import RESULT, leaders, paired_effect, wilson


def folder(root, experiment):
    if not experiment or Path(experiment).name != experiment or experiment in (".", ".."):
        raise ValueError("Expected a single experiment directory name")
    return Path(root) / experiment


def load(path):
    manifest = path / "results.json"
    if path.is_symlink() or manifest.is_symlink() or not manifest.is_file():
        raise ValueError(f"No experiment found for {path.name}")
    report = json.loads(manifest.read_text())

    try:
        if (report["schema"] != RESULT or not isinstance(report["study"]["requirements"], dict)
                or not isinstance(report["provenance"], dict) or not isinstance(report["runs"], list)
                or not report["runs"] or not isinstance(report["comparison"], list) or not report["comparison"]):
            raise ValueError
        for item in report["comparison"]:
            if not isinstance(item["name"], str):
                raise TypeError
            number(item["successes"], "successes", 0, len(report["runs"]), True)
            number(item["any_loss_pct"], "any_loss_pct", 0, 100)
        for row in report["runs"]:
            number(row["trial"], "trial", 1, 10000, True)
            number(row["inputs"]["seed"], "seed", 0, 2**31, True)
            number(row["metrics"]["recovered_pct"], "recovered_pct", 0, 100)
            if (not isinstance(row["design"], str) or not isinstance(row["inputs"]["terrain"], str)
                    or not isinstance(row["metrics"]["success"], bool) or not isinstance(row["events"], list)):
                raise TypeError
            for event in row["events"]:
                if not isinstance(event["event"], str) or not isinstance(event["robot"], str):
                    raise TypeError
    except (ValueError, KeyError, TypeError) as e:
        raise ValueError(f"Invalid results manifest for {path.name}") from e
    return report


def summary(path, report):
    index = path / "index.html"
    return dict(experiment_id=path.name, batch_id=report.get("batch_id"), status=report.get("status", "unknown"),
                started_at=report.get("started_at"), completed_runs=len(report["runs"]),
                expected_runs=report.get("expected_runs"), provenance=report["provenance"],
                comparison=report["comparison"], leaders=leaders(report["comparison"]),
                devices=sorted({r.get("device", "unknown") for r in report["runs"]}),
                all_passed=None if report.get("status") == "partial" else all(r["metrics"]["success"] for r in report["runs"]),
                requirements=report["study"]["requirements"],
                artifacts=dict(results=str(path / "results.json"), report=str(index) if index.is_file() else None))


def page(items, offset, limit):
    number(offset, "offset", 0, 2**53 - 1, True)
    number(limit, "limit", 1, 500, True)
    return dict(total=len(items), offset=offset, items=items[offset:offset + limit],
                next_offset=offset + limit if offset + limit < len(items) else None)


def history(root, query="", limit=20, offset=0):
    """Scan direct children so copied or archived manifests need no separate database."""
    items, skipped = [], []
    for file in Path(root).glob("*/results.json"):
        path = file.parent
        try:
            report = load(path)
            names = [d["name"] for d in report["comparison"]]
            terrain = report["runs"][0]["inputs"]["terrain"]
            batch = report.get("batch_id")
            if query.casefold() not in " ".join([path.name, terrain, batch or "", *names]).casefold():
                continue
            items.append(dict(experiment_id=path.name, batch_id=batch, terrain=terrain, designs=names,
                              started_at=report.get("started_at"), status=report.get("status", "unknown"),
                              completed_runs=len(report["runs"]), updated=file.stat().st_mtime))
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            skipped.append(path.name)
    items.sort(key=lambda item: (item["updated"], item["experiment_id"]), reverse=True)
    return reply("history", skipped=skipped, **page(items, offset, limit))


def selected(report, design, trial):
    if trial is not None:
        number(trial, "trial", 1, 10000, True)
    rows = [r for r in report["runs"] if (design is None or design == r["design"])
            and (trial is None or trial == r["trial"])]
    if not rows:
        raise ValueError("No recorded runs match these filters")
    return rows


def results(root, experiment, *, design=None, trial=None, limit=20, offset=0):
    path = folder(root, experiment)
    report = load(path)
    runs = page(selected(report, design, trial), offset, limit)
    runs["items"] = [{k: v for k, v in row.items() if k != "events"} for row in runs["items"]]
    return reply("results", **summary(path, report), study=report["study"], runs=runs)


def events(root, experiment, *, event_type=None, design=None, trial=None, robot=None, limit=50, offset=0):
    report = load(folder(root, experiment))
    items = []
    for row in selected(report, design, trial):
        connected = set()
        for event in row["events"]:
            label, name = event["robot"], event["event"]
            lost_contact = name == "Offline" and label in connected
            if name == "Connected":
                connected.add(label)
            elif name == "Offline":
                connected.discard(label)
            if robot is not None and robot != label:
                continue
            if event_type and not (event_type.casefold() == name.casefold()
                                   or (event_type == "loss_of_contact" and lost_contact)):
                continue
            items.append(dict(design=row["design"], trial=row["trial"], seed=row["inputs"]["seed"],
                              loss_of_contact=lost_contact, **event))
    return reply("events", experiment_id=experiment, experiment_status=report.get("status", "unknown"),
                 **page(items, offset, limit))


def compare(root, left, right, left_design=None, right_design=None):
    """Pair by actual seeds and realized conditions, never by position in a file."""
    reports = [load(folder(root, key)) for key in (left, right)]
    a, b = (r["study"] for r in reports)
    if parse(Requirements, a["requirements"]) != parse(Requirements, b["requirements"]):
        raise ValueError("Cannot pair studies with different requirements")
    if a.get("failure") != b.get("failure"):
        raise ValueError("Cannot pair studies with different failure injections")
    sides = []
    by_seed = []
    for key, report, design in zip((left, right), reports, (left_design, right_design)):
        name = report["comparison"][0]["name"] if design is None else design
        rows = selected(report, name, None)
        index = {r["inputs"]["seed"]: r for r in rows}
        if len(index) != len(rows):
            raise ValueError("Duplicate seeds within a design")
        by_seed.append(index)
        sides.append(dict(experiment_id=key, design=name, available=len(rows), status=report.get("status", "unknown"),
                          provenance=report["provenance"]))
    x, y = by_seed
    seeds = sorted(x.keys() & y.keys())
    if not seeds:
        raise ValueError("No shared seeds")
    for seed in seeds:
        same_conditions = all(x[seed].get(k) == y[seed].get(k) for k in ("inputs", "soil", "sun_vector", "control_dt"))
        if not same_conditions or bool(a.get("plan")) != bool(b.get("plan")):
            raise ValueError(f"Different simulated conditions at seed {seed}")
    metrics = [[index[seed]["metrics"] for seed in seeds] for index in by_seed]
    for side, values, index in zip(sides, metrics, by_seed):
        side["devices"] = sorted({index[seed].get("device", "unknown") for seed in seeds})
        hits = sum(m["success"] for m in values)
        side.update(successes=hits, success_pct=100 * hits / len(seeds), interval95_pct=wilson(hits, len(seeds)))
    return reply("compare", left=sides[0], right=sides[1], pairs=len(seeds),
                 same_provenance=reports[0]["provenance"] == reports[1]["provenance"],
                 **paired_effect(*metrics))
