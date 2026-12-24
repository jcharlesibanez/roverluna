"""Attach an isolated controller via newline-delimited JSON on standard I/O."""

import argparse
import sys

from ..design import Design
from .bench import controller_loop, course


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--slope", type=float, default=0)
    p.add_argument("--gravity", type=float, default=1.62)
    a = p.parse_args()
    robot = course(Design(), a.slope, a.gravity)
    controller_loop(robot, sys.stdin, sys.stdout, a.steps)


if __name__ == "__main__":
    main()
