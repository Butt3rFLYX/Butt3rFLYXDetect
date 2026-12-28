"""Downloaded MediaPipe models are checked before they are used (no network needed)."""
import hashlib
import io

import pytest

from core import mediapipe_models
from core.config import PROJECT_DIR
from core.mediapipe_models import MODELS, OptionalModelError, ensure_model

NAME = "hand_landmarker.task"
CONTENT = b"model" * 1000


@pytest.fixture
def server(monkeypatch):
    """The download delivers whatever is put into answer["data"] (an exception is raised)."""
    answer = {"data": CONTENT, "timeout": None}

    def urlopen(url, timeout=None):
        answer["timeout"] = timeout
        if isinstance(answer["data"], Exception):
            raise answer["data"]
        return io.BytesIO(answer["data"])

    monkeypatch.setattr(mediapipe_models.urllib.request, "urlopen", urlopen)
    monkeypatch.setitem(MODELS, NAME, (MODELS[NAME][0], hashlib.sha256(CONTENT).hexdigest()))
    return answer


def test_expected_file_is_saved(server, tmp_path):
    path = ensure_model(tmp_path / "models" / NAME, allow_download=True)
    assert path.read_bytes() == CONTENT
    assert server["timeout"]            # a silent server must not block the start for ever
    assert [p.name for p in path.parent.iterdir()] == [NAME]


@pytest.mark.parametrize("data", [CONTENT[:-1], CONTENT + b"x", b"<html>", TimeoutError("timed out")])
def test_wrong_or_failed_download_is_not_kept(server, tmp_path, data):
    server["data"] = data
    with pytest.raises(OptionalModelError, match="Download of hand_landmarker.task failed"):
        ensure_model(tmp_path / NAME, allow_download=True)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", MODELS)
def test_checksums_belong_to_the_models_in_the_repository(name):
    assert hashlib.sha256((PROJECT_DIR / "models" / name).read_bytes()).hexdigest() == MODELS[name][1]
