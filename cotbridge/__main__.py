"""Command line entry point: ``python -m cotbridge``."""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from cotbridge.app import run_until_signalled
from cotbridge.config import Config


def main() -> int:
    parser = argparse.ArgumentParser(prog="cotbridge", description="CoT edge bridge")
    parser.add_argument("--config", type=Path, help="YAML configuration file")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        config = Config.load(args.config)
    except (OSError, ValueError) as error:
        print(f"configuration error: {error}", file=sys.stderr)
        return 2
    try:
        asyncio.run(run_until_signalled(config))
    except (OSError, ValueError) as error:
        # Startup only (GPX file, network address). Once running, a stage failure arrives as an
        # ExceptionGroup, which is a bug and deserves its traceback.
        print(f"startup error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
