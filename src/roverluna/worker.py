"""Private subprocess for one preflighted study or sequential batch."""

import json
import sys
from pathlib import Path

from .experiments import studies
from .study import prepare, simulate


def main():
    request = json.load(sys.stdin)
    for data, path in zip(studies(request["data"]), request["paths"], strict=True):
        job = prepare(data, request["trial"], request["design"])
        simulate(job, request["policy"], Path(path), headless=request["headless"],
                 sensors_enabled=request["sensors"], batch_id=request["batch_id"])


if __name__ == "__main__":
    main()
