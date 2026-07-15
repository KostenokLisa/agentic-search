import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Union


def scan_formats(data_dir: Union[str, Path]) -> Dict[str, Dict[str, int]]:
    """Recursively walk data_dir and count file extensions per subfolder.

    Returns a dict mapping each directory (relative to data_dir, "." for the
    root itself) to a Counter of file extensions found directly inside it.
    """
    data_dir = Path(data_dir)
    counts: Dict[str, Counter] = defaultdict(Counter)

    for path in data_dir.rglob("*"):
        if path.is_file():
            rel_dir = path.parent.relative_to(data_dir)
            key = str(rel_dir) if str(rel_dir) != "." else "."
            ext = path.suffix.lower() or "<no extension>"
            counts[key][ext] += 1

    return {folder: dict(ext_counts) for folder, ext_counts in counts.items()}


def all_formats(per_folder_counts: Dict[str, Dict[str, int]]) -> Dict[str, int]:
    """Aggregate per-folder counts into a single extension -> total count dict."""
    total = Counter()
    for ext_counts in per_folder_counts.values():
        total.update(ext_counts)
    return dict(total)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recursively count file formats under a data folder."
    )
    parser.add_argument("data_dir", type=str, help="Path to the data folder to scan.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        raise NotADirectoryError(f"{data_dir} is not a directory")

    per_folder = scan_formats(data_dir)
    overall = all_formats(per_folder)

    result = {
        "all_formats": overall,
        "per_folder": per_folder,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
