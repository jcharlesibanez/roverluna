"""Contracts shared by the experiment CLI and local MCP server."""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from roverluna import experiments, results
from roverluna.experiments import BATCH, Budget, validate
from roverluna.schema import describe
from roverluna.study import RESULT, STUDY, paired_effect, prepare

SMALL = dict(schema=STUDY, size=32, seconds=1, designs=[dict(roverlings=1)])


def cli(*args, data=None, code=0):
    command = [sys.executable, "-m", "roverluna.cli", *map(str, args), "--json"]
    proc = subprocess.run(command, input=json.dumps(data), capture_output=True, text=True, check=False,
                          env=dict(os.environ, ROVERLUNA_VERBOSE="1"), timeout=180)
    assert proc.returncode == code, (proc.stdout, proc.stderr)
    payload = json.loads(proc.stdout)
    assert payload["schema"] == experiments.API
    return payload


def test_grid_validation_selection_and_aggregate_cost():
    grid = dict(SMALL, trials=3, sweep=dict(strategy=["shared", "independent"], radio_m=[10, 30]))
    batch = dict(schema=BATCH, studies=[SMALL, grid])
    assert validate(batch)["totals"] == dict(trials=4, runs=13, sim_seconds=13)
    selection = prepare(grid)
    assert [(d.strategy, d.radio_m) for d in selection.designs] == [
        ("shared", 10), ("shared", 30), ("independent", 10), ("independent", 30)]
    assert validate(grid, Budget(1, 1, 1), trial=2, design=selection.designs[0].name)["studies"][0]["first_seed"] == 18
    for budget in (Budget(max_trials=3), Budget(max_runs=12), Budget(max_sim_seconds=12)):
        with pytest.raises(ValueError, match="exceeds"):
            validate(batch, budget)
    for axes in (None, {}, {"name": ["x"]}, {"radio_m": [10] * 257}, {"radio_m": []},
                 {"strategy": ["x"]}, {"noise": [1, 1]}, {"wat": [1]}):
        with pytest.raises(ValueError):
            validate(dict(SMALL, sweep=axes))
    for timeout in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            Budget(timeout=timeout)


def test_preflight_and_parser_errors_never_create_a_run(tmp_path):
    assert cli("validate", "-", data=SMALL)["status"] == "valid"
    for bad in (dict(schema=BATCH, studies=[SMALL, dict(SMALL, seconds=0)]), dict(SMALL, trials=3)):
        failed = cli("study", "-", "--root", tmp_path, "--max-runs", 2, data=bad, code=2)
        assert failed["error"]["code"] == "invalid_request"
    assert cli("study", "--trial", "bad", code=2)["status"] == "error"
    timeout = cli("study", "-", "--root", tmp_path, "--timeout", "0.001", data=SMALL, code=124)
    assert timeout["error"]["code"] == "timeout"
    assert not list(tmp_path.iterdir())


def test_headless_batch_and_queries(tmp_path):
    batch = dict(schema=BATCH, studies=[dict(SMALL, sweep=dict(radio_m=[60, 0])), SMALL])
    payload = cli("study", "-", "--headless", "--sensors", "--fail-on-miss", "--root", tmp_path, data=batch, code=3)
    assert payload["status"] == "completed" and not payload["all_passed"]
    a, b = payload["experiments"]
    assert payload["batch_id"] == a["batch_id"] == b["batch_id"]
    assert a["status"] == "completed" and a["completed_runs"] == 2
    assert not a["leaders"] and a["comparison"][0]["misses"] == {"deployment incomplete": 1, "recovered_pct": 1}
    assert a["artifacts"]["report"] is None and not list(tmp_path.rglob("*.html"))
    assert len(list(tmp_path.rglob("*.jsonl.gz"))) == 3
    history = cli("history", "--root", tmp_path, "--query", payload["batch_id"], "--limit", 1)
    assert history["total"] == 2 and history["next_offset"] == 1
    first, second = a["experiment_id"], b["experiment_id"]
    response = cli("results", "--root", tmp_path, "--experiment", first, "--trial", 1, "--limit", 1)
    row = response["runs"]["items"][0]
    assert response["runs"]["total"] == 2 and row["replay"] is None and "events" not in row
    assert "sweep" not in response["study"] and len(response["study"]["designs"]) == 2
    assert cli("events", "--root", tmp_path, "--experiment", first, "--type", "Driving out")["total"] == 2
    diff = cli("compare", first, second, "--root", tmp_path)
    assert diff["pairs"] == 1 and diff["same_provenance"] and diff["median_paired_gain_pp"] == 0
    manifest = Path(a["artifacts"]["results"])
    assert prepare(json.loads(manifest.read_text())).runs == 2
    assert cli("study", "-", "--out", manifest.parent, data=SMALL, code=2)["status"] == "error"


def fixture_report(tmp_path, name, seeds):
    path = tmp_path / name
    path.mkdir()
    rows = [dict(trial=i, design="A", inputs=dict(terrain="surface", seed=seed),
                 metrics=dict(success=seed > 1, recovered_pct=seed),
                 events=[dict(robot="C1 · S1", time_s=t, event=status)
                         for t, status in enumerate(["Offline", "Connected", "Offline"])])
            for i, seed in enumerate(seeds, 1)]
    report = dict(schema=RESULT, runs=rows, provenance={}, study=dict(requirements={}),
                  comparison=[dict(name="A", successes=1, any_loss_pct=0)])
    (path / "results.json").write_text(json.dumps(report))
    return report


def test_history_safety_and_event_transitions(tmp_path):
    fixture_report(tmp_path, "original", [2, 3])
    (tmp_path / "link").symlink_to(tmp_path / "original", target_is_directory=True)
    assert results.history(tmp_path)["skipped"] == ["link"]
    for name in ("link", ".", "..", "../original", "/tmp", "other/dir"):
        with pytest.raises(ValueError):
            results.results(tmp_path, name)
    assert results.results(tmp_path, "original")["status"] == "unknown"
    assert results.events(tmp_path, "original", event_type="offline")["total"] == 4
    drops = results.events(tmp_path, "original", event_type="loss_of_contact", trial=2)
    assert drops["total"] == 1 and drops["items"][0]["time_s"] == 2
    with pytest.raises(ValueError):
        results.events(tmp_path, "original", limit=-1)


def test_partial_checkpoints_and_invalid_manifests(tmp_path):
    report = fixture_report(tmp_path, "partial", [2])
    path = tmp_path / "partial/results.json"
    path.write_text(json.dumps(dict(report, status="partial", expected_runs=3)))
    saved = results.results(tmp_path, "partial")
    assert saved["completed_runs"] == 1 and saved["expected_runs"] == 3 and saved["all_passed"] is None
    del report["runs"][0]["metrics"]["success"]
    path.write_text(json.dumps(report))
    assert results.history(tmp_path)["skipped"] == ["partial"]
    with pytest.raises(ValueError, match="Invalid results manifest"):
        results.results(tmp_path, "partial")


def test_matching_is_by_actual_inputs_and_test_is_paired(tmp_path):
    fixture_report(tmp_path, "a", [1, 2, 3])
    b = fixture_report(tmp_path, "b", [3, 2, 4])
    result = results.compare(tmp_path, "a", "b")
    assert result["pairs"] == 2 and result["left"]["available"] == 3
    assert result["median_paired_gain_pp"] == result["success_change_pp"] == 0
    b["study"]["requirements"]["return_home"] = True
    (tmp_path / "b/results.json").write_text(json.dumps(b))
    with pytest.raises(ValueError, match="requirements"):
        results.compare(tmp_path, "a", "b")
    b["study"]["requirements"] = {}
    b["runs"][0]["inputs"]["terrain"] = "cave"
    (tmp_path / "b/results.json").write_text(json.dumps(b))
    with pytest.raises(ValueError, match="conditions"):
        results.compare(tmp_path, "a", "b")
    fixture_report(tmp_path, "c", [6])
    with pytest.raises(ValueError, match="shared"):
        results.compare(tmp_path, "a", "c")
    effect = paired_effect([dict(success=False, recovered_pct=0)] * 6, [dict(success=True, recovered_pct=5)] * 6)
    assert effect["mcnemar_exact_p"] == pytest.approx(0.03125)
    assert effect["success_change_pp"] == 100 and effect["median_paired_gain_pp"] == 5


def test_published_schema():
    jsonschema = pytest.importorskip("jsonschema")
    contract = describe()
    schema = contract["input_schema"]
    jsonschema.Draft202012Validator.check_schema(schema)
    for spec in [contract["example"], *(json.loads(p.read_text()) for p in Path("examples").glob("*.json"))]:
        jsonschema.validate(spec, schema)
        validate(spec)


def test_stdio_mcp_client(tmp_path):
    pytest.importorskip("mcp")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def exercise():
        params = StdioServerParameters(command=sys.executable,
                                       args=["-m", "roverluna.mcp_server", "--root", str(tmp_path), "--max-runs", "1"],
                                       env={k: v for k, v in os.environ.items() if k.startswith("WARP_")})
        async with stdio_client(params) as streams, ClientSession(*streams) as client:
            await client.initialize()
            tools = await client.list_tools()
            assert {t.name for t in tools.tools} == {"schema", "validate", "study", "history", "results", "events", "compare"}
            schema = await client.call_tool("schema", {})
            assert schema.structuredContent["budget"]["max_runs"] == 1
            forbidden = await client.call_tool("study", {"data": SMALL, "root": ".."})
            assert forbidden.isError
            costly = await client.call_tool("study", {"data": dict(SMALL, trials=2)})
            assert costly.isError and costly.structuredContent["status"] == "error"
            assert not list(tmp_path.iterdir())
            valid = await client.call_tool("validate", {"data": SMALL})
            assert valid.structuredContent["totals"]["runs"] == 1
            run = await client.call_tool("study", {"data": SMALL})
            assert not run.isError, run.content
            key = run.structuredContent["experiment_id"]
            saved = await client.call_tool("results", {"experiment": key})
            assert saved.structuredContent["runs"]["total"] == 1
            assert not list(tmp_path.rglob("*.html"))

    asyncio.run(exercise())
