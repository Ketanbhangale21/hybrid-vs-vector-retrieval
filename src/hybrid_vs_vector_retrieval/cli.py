import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="hvr", description=__doc__)
    parser.add_subparsers(dest="command", required=True)
    parser.parse_args()
