import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.build_utkface_annotations import age_to_group, parse_utkface_filename


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/build_utkface_annotations.py"


@pytest.mark.parametrize("age,group", [
    (0, "child"), (12, "child"), (13, "teen"), (19, "teen"),
    (20, "young adult"), (39, "young adult"), (40, "middle-aged adult"),
    (59, "middle-aged adult"), (60, "older adult"), (116, "older adult"),
])
def test_age_group_boundaries(age, group):
    assert age_to_group(age) == group


def test_filename_labels_are_parsed():
    assert parse_utkface_filename(Path("26_1_2_20170116174525125.jpg")) == (26, 1, 2)


@pytest.mark.parametrize("name,message", [
    ("26_1.jpg", "Invalid UTKFace filename"),
    ("x_1_2_0.jpg", "Unable to parse"),
    ("-5_1_2_0.jpg", "Negative age"),
    ("26_2_2_0.jpg", "Unknown gender"),
    ("26_1_5_0.jpg", "Unknown race"),
])
def test_invalid_filenames_are_rejected(name, message):
    with pytest.raises(ValueError, match=message):
        parse_utkface_filename(Path(name))


def test_script_writes_aligned_annotation_files(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    for name in ["8_0_1_0.jpg", "45_1_3_0.png", "notes.txt"]:
        (image_dir / name).write_bytes(b"")
    output_dir = tmp_path / "out"

    subprocess.run([sys.executable, str(SCRIPT), "--image-dir", str(image_dir),
                    "--output-dir", str(output_dir)], check=True, capture_output=True)

    def load(name):
        return json.loads((output_dir / name).read_text(encoding="utf-8"))

    age, gender, race = (load(f"annotations_{k}.json") for k in ("age", "gender", "race"))
    assert [r["answer"] for r in age] == ["middle-aged adult", "child"]
    assert [r["answer"] for r in gender] == ["female", "male"]
    assert [r["answer"] for r in race] == ["Indian", "Black"]
    assert [r["image"] for r in age] == [r["image"] for r in race] == ["45_1_3_0.png", "8_0_1_0.jpg"]
    assert load("annotations_all3.json") == age + gender + race


def test_script_rejects_empty_image_directory(tmp_path):
    result = subprocess.run([sys.executable, str(SCRIPT), "--image-dir", str(tmp_path),
                             "--output-dir", str(tmp_path / "out")], capture_output=True, text=True)
    assert result.returncode != 0
    assert "No images found" in result.stderr


@pytest.mark.parametrize("make", ["missing", "file"])
def test_script_rejects_image_dir_that_is_not_a_directory(tmp_path, make):
    image_dir = tmp_path / "images"
    if make == "file":
        image_dir.write_bytes(b"")
    result = subprocess.run([sys.executable, str(SCRIPT), "--image-dir", str(image_dir),
                             "--output-dir", str(tmp_path / "out")], capture_output=True, text=True)
    assert result.returncode == 2
    assert "--image-dir is not a directory" in result.stderr
    assert "Traceback" not in result.stderr
    assert not (tmp_path / "out").exists()
