"""
import_collected.py - add a folder of new labeled photos to data/raw_own/ (our own dataset).

What this does:
    Takes a folder laid out like the phone app's collect folder:
        <folder>/triangle/  quadrilateral/  ellipse/  unknown_symbol/   (photos; any subset)
        <folder>/metadata.csv                                          (optional)
    and for every photo:
      1. copies it into data/raw_own/<class>/ (skipping files that are already there),
      2. adds a row to data/raw_own/metadata.csv (created with the right header if missing).
    Rows come from the folder's metadata.csv when it has one (the phone app writes it).
    Without one (e.g. iPhone photos sorted into class folders in Google Drive), every photo
    gets the --drawer-id you give, and --notes (e.g. "iphone").

Why:
    prepare_data.py reads data/raw_own/metadata.csv to split our photos by drawer
    (CLAUDE.md §5c). This script just saves typing those rows by hand.

Usage (bash, from the repo root):
    adb pull /sdcard/Android/data/edu.cs471.symbolcnn/files/collect data/incoming/
    python scripts/import_collected.py data/incoming/collect
    python scripts/import_collected.py ~/Downloads/iphone_batch --drawer-id D02 --notes iphone
Then run scripts/prepare_data.py again.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["unknown_symbol", "triangle", "quadrilateral", "ellipse"]
COLUMNS = ["filename", "class", "drawer_id", "pen", "surface", "distance_m", "angle_deg", "lighting", "notes"]
PHOTO_TYPES = {".jpg", ".jpeg", ".png"}


def read_rows(folder: Path, drawer_id: str | None, notes: str) -> tuple[list[dict], list[str]]:
    """The rows to import: from the folder's metadata.csv, or one per photo in the class folders."""
    problems = []
    if (folder / "metadata.csv").exists():
        with (folder / "metadata.csv").open(newline="", encoding="utf-8-sig") as f:
            rows = [{c: (row.get(c) or "").strip() for c in COLUMNS} for row in csv.DictReader(f)]
        return rows, problems
    if not drawer_id:
        return [], [f"{folder} has no metadata.csv, so --drawer-id is needed (who drew these)"]
    rows = []
    for label in CLASSES:
        for photo in sorted((folder / label).glob("*")) if (folder / label).is_dir() else []:
            if photo.suffix.lower() in PHOTO_TYPES:
                rows.append({c: "" for c in COLUMNS} | {"filename": photo.name, "class": label,
                                                         "drawer_id": drawer_id, "notes": notes})
            elif photo.suffix.lower() in {".heic", ".heif"}:
                problems.append(f"{photo.name}: HEIC photo skipped. Set the iPhone to Most Compatible "
                                "(Settings > Camera > Formats) or convert it to JPG first")
    return rows, problems


def import_folder(folder: Path, raw_own: Path, drawer_id: str | None = None, notes: str = "") -> tuple[int, list[str]]:
    """Copy photos and add metadata rows. Returns (photos added, problems)."""
    rows, problems = read_rows(folder, drawer_id, notes)
    metadata = raw_own / "metadata.csv"
    existing = set()
    if metadata.exists():
        with metadata.open(newline="", encoding="utf-8-sig") as f:
            existing = {(row["class"], row["filename"]) for row in csv.DictReader(f)}
    added = []
    for row in rows:
        source = folder / row["class"] / row["filename"]
        if row["class"] not in CLASSES:
            problems.append(f"{row['filename']}: class '{row['class']}' is not one of {CLASSES}")
        elif not row["drawer_id"]:
            problems.append(f"{row['filename']}: drawer_id is empty")
        elif not source.exists():
            problems.append(f"{row['filename']}: file not found in {folder / row['class']}")
        elif (row["class"], row["filename"]) not in existing:
            (raw_own / row["class"]).mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, raw_own / row["class"] / row["filename"])
            existing.add((row["class"], row["filename"]))
            added.append(row)
    if added:
        new_file = not metadata.exists()
        raw_own.mkdir(parents=True, exist_ok=True)
        with metadata.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=COLUMNS)
            if new_file:
                writer.writeheader()
            writer.writerows(added)
    return len(added), problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Add a folder of labeled photos to data/raw_own/.")
    parser.add_argument("folder", help="folder with triangle/ quadrilateral/ ellipse/ unknown_symbol/ inside")
    parser.add_argument("--drawer-id", default=None, help="who drew them (only for folders without metadata.csv)")
    parser.add_argument("--notes", default="", help="text for the notes column, e.g. iphone")
    parser.add_argument("--raw-own", default=str(REPO_ROOT / "data" / "raw_own"))
    args = parser.parse_args(argv)

    added, problems = import_folder(Path(args.folder), Path(args.raw_own), args.drawer_id, args.notes)
    for problem in problems:
        print(f"  problem: {problem}")
    print(f"Added {added} photos to {args.raw_own}. Next: python scripts/prepare_data.py")
    return 1 if problems and not added else 0


if __name__ == "__main__":
    sys.exit(main())
