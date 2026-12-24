"""Local, stdio-only experiment tools. The server operator selects storage, weights and limits."""

import argparse
import asyncio
import json
from pathlib import Path

from . import experiments, results
from .cli import DEFAULT_POLICY
from .experiments import Budget
from .schema import describe, obj

DEFAULT_LIMITS = Budget(max_trials=100, max_runs=100, max_sim_seconds=36000, timeout=1800)


def make_server(root, policy, budget):
    from mcp import types
    from mcp.server import Server

    server = Server("roverluna", instructions="Call schema for settings and budgets. Validate before running simulations.")
    lock = asyncio.Lock()
    string = dict(type="string")
    filters = dict(design=string, trial=dict(type="integer", minimum=1))
    paging = dict(offset=dict(type="integer", minimum=0), limit=dict(type="integer", minimum=1, maximum=500))
    selection = dict(experiment=string, **filters, **paging)
    inputs = obj(dict(data=dict(type="object", description="Inline study or batch from schema."), **filters), ["data"])

    def tool(name, description, schema):
        return types.Tool(name=name, description=description, inputSchema=schema,
                          annotations=types.ToolAnnotations(readOnlyHint=name != "study", destructiveHint=False))

    tools = [
        tool("schema", "Get study and batch JSON Schema, example and server limits.", obj({})),
        tool("validate", "Validate input and estimate total runs and simulated seconds.", inputs),
        tool("study", "Run a headless simulation or sequential batch. Saves a new experiment per study.", inputs),
        tool("history", "Search saved experiment IDs, batch IDs, terrains and designs.", obj(dict(query=string, **paging))),
        tool("results", "Read aggregate statistics and filtered trial metrics with inputs and provenance.",
             obj(selection, ["experiment"])),
        tool("events", "Query robot events. event_type accepts a label or loss_of_contact for a dropped link.",
             obj(dict(selection, robot=string, event_type=string), ["experiment"])),
        tool("compare", "Compare right minus left on matching seeds. Defaults to each first recorded design.",
             obj(dict(left=string, right=string, left_design=string, right_design=string), ["left", "right"])),
    ]

    @server.list_tools()
    async def list_tools():
        return tools

    @server.call_tool()
    async def call_tool(name, arguments):
        try:
            if name == "schema":
                return describe(budget)
            if name in ("study", "validate"):
                if len(json.dumps(arguments)) > 262144:
                    raise ValueError("Study request exceeds 256 KiB")
                if name == "validate":
                    return experiments.validate(budget=budget, **arguments)
                if lock.locked():
                    raise ValueError("A study is already running")
                async with lock:
                    return await experiments.run(root=root, policy=policy, budget=budget, **arguments)
            readers = dict(history=results.history, results=results.results, events=results.events, compare=results.compare)
            if name not in readers:
                raise ValueError("Unknown tool")
            return readers[name](root, **arguments)
        except (ValueError, OSError, RuntimeError) as exc:
            payload = experiments.error(name, exc)
            return types.CallToolResult(isError=True, structuredContent=payload,
                                        content=[types.TextContent(type="text", text=json.dumps(payload))])

    return server


async def serve(args):
    from mcp.server.stdio import stdio_server

    budget = Budget(args.max_trials, args.max_runs, args.max_sim_seconds, args.timeout)
    server = make_server(args.root, args.policy, budget)
    async with stdio_server() as streams:
        await server.run(*streams, server.create_initialization_options())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument("--policy", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--max-trials", type=int, default=DEFAULT_LIMITS.max_trials)
    parser.add_argument("--max-runs", type=int, default=DEFAULT_LIMITS.max_runs)
    parser.add_argument("--max-sim-seconds", type=int, default=DEFAULT_LIMITS.max_sim_seconds)
    parser.add_argument("--timeout", type=float, default=DEFAULT_LIMITS.timeout)
    try:
        asyncio.run(serve(parser.parse_args()))
    except ModuleNotFoundError as exc:
        if exc.name != "mcp":
            raise
        parser.error("Install the optional SDK with uv sync --extra agent")
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
