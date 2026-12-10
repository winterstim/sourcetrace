import os
import shutil
from pathlib import Path


def swap_directory(staged: Path, live: Path) -> None:
    """Replace `live` with a copy of `staged` using two renames, keeping the old tree until done."""
    live.parent.mkdir(parents=True, exist_ok=True)
    incoming = live.with_name(f".{live.name}.incoming")
    previous = live.with_name(f".{live.name}.previous")
    for leftover in (incoming, previous):
        if leftover.exists():
            shutil.rmtree(leftover)
    shutil.copytree(staged, incoming)
    if live.exists():
        os.replace(live, previous)
    os.replace(incoming, live)
    if previous.exists():
        shutil.rmtree(previous)


def swap_file(staged: Path, live: Path) -> None:
    """Copy `staged` next to `live` and rename it into place."""
    live.parent.mkdir(parents=True, exist_ok=True)
    incoming = live.with_name(f".{live.name}.incoming")
    shutil.copyfile(staged, incoming)
    os.replace(incoming, live)
