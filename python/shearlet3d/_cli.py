"""Console and python -m both enter the standalone binary's Rust parser."""
import sys


def main():
    from ._native import run_cli
    arguments = ["shearlet3d", *sys.argv[1:]]
    if "diagnostics" in arguments or any(value.startswith(("cuda:", "--backend=cuda:")) for value in arguments):
        from ._cuda import prepare
        prepare()
    return run_cli(arguments)
