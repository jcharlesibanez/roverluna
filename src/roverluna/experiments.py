"""Shared CLI and MCP experiment operations. Only the worker loads the physics stack."""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .design import check_keys, number
from .study import prepare

API = "roverluna.agent.v1"
BATCH = "roverluna.batch.v1"
LIMITATIONS = (
    "Simulation only. Contact, sensor and energy estimates need hardware validation. "
    "Intervals describe sampling under this model. Paired tests are unadjusted for multiple comparisons."
)


def reply(operation, status="ok", **fields):
    return dict(schema=API, operation=operation, status=status, limitations=LIMITATIONS, **fields)


def error(operation, exc):
    code = "timeout" if isinstance(exc, TimeoutError) else "invalid_request" if isinstance(exc, ValueError) else "execution_error"
    details = dict(code=code, message=str(exc))
    if hasattr(exc, "experiment_ids"):
        details["experiment_ids"] = exc.experiment_ids
    return reply(operation, "error", error=details)


@dataclass(frozen=True)
class Budget:
    max_trials: int | None = None
    max_runs: int | None = None
    max_sim_seconds: int | None = None
    timeout: float | None = None

    def __post_init__(self):
        for key, value in asdict(self).items():
            if value is not None:
                number(value, key, 0.001 if key == "timeout" else 1, 2**53 - 1, key != "timeout")

    def check(self, totals):
        for key, cost in totals.items():
            limit = getattr(self, "max_" + key)
            if limit is not None and cost > limit:
                raise ValueError(f"Requested {cost} {key} exceeds max_{key}={limit}")


def studies(data):
    if isinstance(data, dict) and data.get("schema") == BATCH:
        check_keys(data, ("schema", "studies"), "batch")
        items = data.get("studies")
        if not isinstance(items, list) or not items:
            raise ValueError("Expected a non-empty studies array")
        return items
    return [data]


def validate(data, budget=Budget(), *, trial=None, design=None):
    """Validate the entire batch before starting a worker or creating any files."""
    json.dumps(data, allow_nan=False)
    plans = []
    totals = dict(trials=0, runs=0, sim_seconds=0)
    for i, item in enumerate(studies(data), 1):
        try:
            job = prepare(item, trial, design)
        except ValueError as e:
            raise ValueError(f"Study {i}: {e}") from e
        costs = dict(trials=len(job.trials), runs=job.runs, sim_seconds=job.runs * job.study.seconds)
        for key, cost in costs.items():
            totals[key] += cost
        budget.check(totals)
        plans.append(dict(terrain=job.study.terrain, first_seed=job.study.seed + job.trials.start - 1,
                          designs=[d.name for d in job.designs], **costs))
    return reply("validate", "valid", totals=totals, studies=plans, budget=asdict(budget))


async def run(data, root, policy, budget=Budget(), *, out=None, trial=None, design=None,
              headless=True, sensors=False, progress=False):
    """Contain native output and stop the entire simulation worker on timeout or cancellation."""
    from .results import load, summary

    plan = validate(data, budget, trial=trial, design=design)
    if not Path(policy).is_file():
        raise ValueError(f"No policy at {policy}")
    count = len(plan["studies"])
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:10]
    batch_id = "batch-" + stamp if data.get("schema") == BATCH else None
    if out is not None:
        if batch_id:
            raise ValueError("Use --root for a batch, not --out")
        paths = [Path(out).resolve()]
    else:
        paths = [Path(root) / (f"study-{stamp}" + (f"-{i+1:03}" if batch_id else "")) for i in range(count)]
    for path in paths:
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise ValueError(f"Choose an empty output directory to preserve earlier trials: {path}")
    request = dict(data=data, trial=trial, design=design, paths=list(map(str, paths)), policy=str(policy),
                   headless=headless, sensors=sensors, batch_id=batch_id)
    payload = json.dumps(request, allow_nan=False).encode()
    worker = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "roverluna.worker", stdin=asyncio.subprocess.PIPE,
        stdout=None if progress else 2, stderr=asyncio.subprocess.PIPE)
    try:
        async with asyncio.timeout(budget.timeout):
            _, diagnostics = await worker.communicate(payload)
    except TimeoutError as e:
        exc = TimeoutError(f"Worker exceeded {budget.timeout}s. Check history for {batch_id or paths[0].name}")
        exc.experiment_ids = [path.name for path in paths]
        raise exc from e
    finally:
        if worker.returncode is None:
            worker.kill()
            await worker.wait()
    if diagnostics:
        print(diagnostics.decode(errors="replace"), file=sys.stderr, end="")
    if worker.returncode:
        reason = diagnostics.decode(errors="replace").strip().splitlines()
        exc = RuntimeError(reason[-1] if reason else f"Simulation worker exited with {worker.returncode}")
        exc.experiment_ids = [path.name for path in paths]
        raise exc
    reports = [summary(path, load(path)) for path in paths]
    result = reports[0]
    if batch_id:
        result = dict(status="completed", batch_id=batch_id, experiments=reports,
                      all_passed=all(r["all_passed"] for r in reports))
    return reply("study", totals=plan["totals"], budget=plan["budget"], **result)
