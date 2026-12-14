"""Command line for the setup steps: `uv run python -m dbscout.setup <step>`."""

import argparse
import sys
from collections.abc import Sequence

from dbscout.data.bird import load_bird_dev
from dbscout.setup.bird_dev import bird_dev_space_need, prepare_bird_dev
from dbscout.setup.disk import check_free_space
from dbscout.setup.downloads import (
    HubDownloader,
    data_space_needs,
    download_data,
    download_model,
    model_space_need,
)
from dbscout.setup.errors import MissingInputError, SetupError
from dbscout.setup.gold_check import judge, score_gold_sql
from dbscout.setup.paths import DataLayout, hub_cache_dir
from dbscout.setup.train_dbs import (
    BIRD_TRAIN_DATABASE_PREFIXES,
    prepare_training_databases,
)

DEFAULT_CHECK_WORKERS = 4


def main(argv: Sequence[str] | None = None) -> int:
    """Runs one setup step.

    Returns:
        The process exit code: 0 on success, 1 on a setup error or a failed check.
    """
    args = _parser().parse_args(argv)
    layout = DataLayout.from_env()
    hub_cache = hub_cache_dir()
    try:
        if args.step == "disk":
            check_free_space(
                [
                    *data_space_needs(layout),
                    bird_dev_space_need(layout),
                    model_space_need(hub_cache),
                ]
            )
            print("Disk space: enough for everything still to download", flush=True)
        elif args.step == "data":
            download_data(layout, HubDownloader())
        elif args.step == "bird-dev":
            prepare_bird_dev(layout)
        elif args.step == "train-dbs":
            prepare_training_databases(layout)
        elif args.step == "bird-train-dbs":
            prepare_training_databases(layout, BIRD_TRAIN_DATABASE_PREFIXES)
        elif args.step == "model":
            download_model(hub_cache, HubDownloader())
        elif args.step == "check":
            return _run_check(layout, args.workers)
    except SetupError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


def _run_check(layout: DataLayout, workers: int) -> int:
    if not layout.bird_dev_root.is_dir():
        raise MissingInputError(
            f"{layout.bird_dev_root} does not exist; run `just bird-dev` first"
        )
    examples = load_bird_dev(layout.bird_dev_json, layout.omnisql_dev_json)
    print(
        f"Scoring the correct SQL of {len(examples):,} BIRD dev questions "
        f"with {workers} workers; this takes a few minutes",
        flush=True,
    )
    verdict = judge(score_gold_sql(examples, layout.bird_dev_root, workers))
    print("\n".join(verdict.lines), flush=True)
    return 0 if verdict.passed else 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m dbscout.setup",
        description="Download and prepare the data and model the baseline uses. "
        "Data goes to $DBSCOUT_DATA (default ~/data/sql); the model goes to the "
        "Hugging Face cache.",
    )
    steps = parser.add_subparsers(dest="step", required=True)
    steps.add_parser("disk", help="fail early if the disk is too small")
    steps.add_parser("data", help="download SkyRL's questions and OmniSQL's databases")
    steps.add_parser("bird-dev", help="unzip BIRD dev and prepare it for SkyRL")
    steps.add_parser(
        "train-dbs", help="unzip the SynSQL and Spider databases SkyRL trains on"
    )
    steps.add_parser("bird-train-dbs", help="unzip BIRD train's databases (32.4 GB)")
    steps.add_parser("model", help="download Qwen3-4B")
    check = steps.add_parser("check", help="score BIRD dev's correct SQL")
    check.add_argument("--workers", type=int, default=DEFAULT_CHECK_WORKERS)
    return parser


if __name__ == "__main__":
    sys.exit(main())
