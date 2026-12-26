"""Loading of the photos in known_faces/ (generated colour images and a fake library, no real faces)."""
import sys
import types

import pytest
from PIL import Image

import action_recognition_app
from core.face_identity import FaceIdentifier

ORIENTATION = 0x0112


@pytest.fixture
def seen(monkeypatch):
    """Images handed to the fake face_recognition library."""
    images = []
    lib = types.ModuleType("face_recognition")
    lib.face_encodings = lambda image, locations=None: images.append(image) or ["encoding"]
    monkeypatch.setitem(sys.modules, "face_recognition", lib)
    return images


def save_photo(path, orientation=None):
    """40x20 image, left half red, right half blue."""
    img = Image.new("RGB", (40, 20), (255, 0, 0))
    img.paste((0, 0, 255), (20, 0, 40, 20))
    exif = Image.Exif()
    if orientation:
        exif[ORIENTATION] = orientation
    path.parent.mkdir(exist_ok=True)
    img.save(path, exif=exif)


@pytest.mark.parametrize("identifier", [FaceIdentifier, action_recognition_app.FaceIdentifier])
def test_portrait_phone_photo_is_turned_upright(tmp_path, seen, identifier):
    save_photo(tmp_path / "Example" / "phone.png", orientation=6)      # 6 = turn 90 degrees clockwise
    ident = identifier(str(tmp_path))
    assert ident.labels == ["Example"]
    assert seen[0].shape == (40, 20, 3)
    assert tuple(seen[0][0, 0]) == (255, 0, 0) and tuple(seen[0][-1, 0]) == (0, 0, 255)


def test_normal_photo_is_unchanged_and_broken_file_is_skipped(tmp_path, seen):
    save_photo(tmp_path / "Example" / "photo.png")
    (tmp_path / "Example" / "broken.jpg").write_bytes(b"not an image")
    ident = FaceIdentifier(str(tmp_path))
    assert ident.summary == "1 faces / 1 people"
    assert seen[0].shape == (20, 40, 3)


def test_photo_with_damaged_exif_data_is_still_used(tmp_path, seen):
    (tmp_path / "Example").mkdir()
    Image.new("RGB", (40, 20), "red").save(tmp_path / "Example" / "a.png", exif=b"Exif\x00\x00garbage!")
    assert FaceIdentifier(str(tmp_path)).labels == ["Example"]


def test_partly_damaged_picture_is_skipped(tmp_path, seen):
    (tmp_path / "Example").mkdir()
    path = tmp_path / "Example" / "damaged.png"
    Image.effect_noise((200, 200), 100).save(path)
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 255                                        # one wrong byte in the middle
    path.write_bytes(data)
    assert FaceIdentifier(str(tmp_path)).labels == [] and seen == []
