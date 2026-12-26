"""Command line: `bioinsight download`, `bioinsight train`, `bioinsight analyse`."""

import argparse
import logging
import sys
from pathlib import Path

from bioinsight.config import DATA_DIR, DATABASE_URL, MODEL_DIR


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bioinsight", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("download", help="fetch both lung cancer cohorts (about 180 MB)")
    train = commands.add_parser("train", help="compare models and test them on Uppsala")
    train.add_argument("--results", type=Path, default=Path("results"))

    analyse = commands.add_parser("analyse", help="analyse your own expression matrix")
    analyse.add_argument("expression", type=Path, help="genes in rows, samples in columns")
    analyse.add_argument("labels", type=Path, help="two columns: sample, group")
    analyse.add_argument("--group", help="group to compare (default: last alphabetically)")
    analyse.add_argument("--reference", help="group to compare against")
    analyse.add_argument("--output", type=Path, default=Path("report.html"))

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")

    from bioinsight.data.io import DataError, read_expression, read_labels

    try:
        if args.command == "download":
            from bioinsight.data.recount import prepare
            prepare(DATA_DIR)
        elif args.command == "train":
            from bioinsight.lung import run
            run(DATA_DIR, MODEL_DIR, args.results, DATABASE_URL)
        else:
            from bioinsight.analysis import analyse as run_analysis
            from bioinsight.report import render_report
            result = run_analysis(read_expression(args.expression), read_labels(args.labels),
                                  args.group, args.reference, name=args.expression.name)
            args.output.write_text(render_report(result), encoding="utf-8")
            logging.info("Report written to %s", args.output)
    except (DataError, FileNotFoundError) as error:
        logging.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
