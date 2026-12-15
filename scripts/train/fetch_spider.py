"""Range-reads Spider out of the pinned OmniSQL data.zip, without downloading all of it.

data.zip (22.2 GB) holds Spider's databases (data/spider/database/, 0.88 GB unzipped,
98 MB compressed) and question files. This reads only those members over HTTP range
requests, checks each one's CRC32 as it unzips (zipfile does), keeps data.zip's own
layout under OUT (so OUT/data is the database root for data="spider" rows), and makes
the databases read-only. Files already present at the right size are skipped.

    uv run python scripts/train/fetch_spider.py ~/data/spider          # B0 on the Mac
    uv run python scripts/train/fetch_spider.py /root/spider --databases-only  # a pod
"""

import argparse
import zipfile
from pathlib import Path

from huggingface_hub import HfFileSystem

from dbscout.data.databases import make_databases_read_only
from dbscout.setup.pins import OMNISQL_DATABASES

DATABASES = "data/spider/database/"
QUESTION_FILES = (
    "data/spider/train_spider.json",
    "data/spider/train_others.json",
    "data/spider/tables.json",
    "data/spider/train_gold.sql",
    "data/spider/README.txt",
    "data/train_spider.json",  # OmniSQL's prompts for train_spider.json
)
MAX_BYTES = 2_000_000_000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--databases-only", action="store_true")
    args = parser.parse_args()
    wanted = set() if args.databases_only else set(QUESTION_FILES)
    repo = OMNISQL_DATABASES
    path = f"datasets/{repo.repo_id}@{repo.revision}/{repo.files[0].name}"
    with HfFileSystem().open(path, "rb", block_size=8 << 20) as remote:
        archive = zipfile.ZipFile(remote)
        members = [
            info
            for info in archive.infolist()
            if not info.is_dir()
            and (info.filename.startswith(DATABASES) or info.filename in wanted)
        ]
        total = sum(info.file_size for info in members)
        if total > MAX_BYTES:
            raise SystemExit(f"{total / 1e9:.2f} GB unzipped is over the 2 GB cap")
        print(f"{len(members)} files, {total / 1e9:.3f} GB unzipped", flush=True)
        for info in members:
            target = args.out / info.filename
            if not (target.is_file() and target.stat().st_size == info.file_size):
                archive.extract(info, args.out)
    changed = make_databases_read_only(args.out / DATABASES)
    print(f"done; {changed} databases made read-only", flush=True)


if __name__ == "__main__":
    main()
