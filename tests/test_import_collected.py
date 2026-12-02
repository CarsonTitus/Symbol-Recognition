"""
test_import_collected.py - check that collected photos land in data/raw_own with correct metadata.

Run with:  pytest
"""
import csv
import importlib.util
import sys
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("import_collected", REPO_ROOT / "scripts" / "import_collected.py")
importer = importlib.util.module_from_spec(_spec)
sys.modules["import_collected"] = importer
_spec.loader.exec_module(importer)


def _photo(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), "white").save(path)


def _rows(raw_own: Path):
    with (raw_own / "metadata.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def test_phone_folder_with_metadata(tmp_path):
    collect, raw_own = tmp_path / "collect", tmp_path / "raw_own"
    _photo(collect / "triangle" / "t1.jpg")
    _photo(collect / "ellipse" / "e1.jpg")
    (collect / "metadata.csv").write_text("filename,class,drawer_id,pen,surface,distance_m,angle_deg,lighting,notes\n"
                                          "t1.jpg,triangle,D01,,,,,,pixel app\ne1.jpg,ellipse,D01,,,,,,pixel app\n")
    added, problems = importer.import_folder(collect, raw_own)
    assert (added, problems) == (2, [])
    assert (raw_own / "triangle" / "t1.jpg").exists()
    assert [r["filename"] for r in _rows(raw_own)] == ["t1.jpg", "e1.jpg"]
    # Importing the same folder again adds nothing (no duplicate rows).
    assert importer.import_folder(collect, raw_own)[0] == 0
    assert len(_rows(raw_own)) == 2


def test_folder_without_metadata_needs_a_drawer(tmp_path):
    batch, raw_own = tmp_path / "iphone", tmp_path / "raw_own"
    _photo(batch / "quadrilateral" / "IMG_1.jpg")
    (batch / "quadrilateral" / "IMG_2.HEIC").write_bytes(b"x")
    added, problems = importer.import_folder(batch, raw_own)
    assert added == 0 and "--drawer-id" in problems[0]
    added, problems = importer.import_folder(batch, raw_own, drawer_id="D02", notes="iphone")
    assert added == 1 and "HEIC" in problems[0]
    row = _rows(raw_own)[0]
    assert (row["class"], row["drawer_id"], row["notes"]) == ("quadrilateral", "D02", "iphone")
