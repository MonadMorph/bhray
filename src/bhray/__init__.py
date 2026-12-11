"""bhray: ray tracing the view of a camera near (and later falling into) a Kerr black hole."""

import argparse


def main() -> None:
    from . import bench, render

    parser = argparse.ArgumentParser(prog="bhray")
    sub = parser.add_subparsers(dest="command", required=True)
    render.add_arguments(sub.add_parser("render", help="render one frame from a static camera"))
    bench.add_arguments(sub.add_parser("bench", help="time the backends and GPU kernels"))
    args = parser.parse_args()
    if args.command == "render":
        render.render(args)
    elif args.command == "bench":
        bench.bench(args)
