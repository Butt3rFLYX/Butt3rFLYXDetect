"""Face identity must follow the settings while the app is running (no real faces or models used)."""
import copy

import pytest

import core.face_identity
from core.action_engine import _PersonState
from core.config import AppConfig
from core.pipeline import VisionPipeline


class FakeIdentifier:
    def __init__(self, known_dir):
        self.known_dir = known_dir
        self.summary = "1 faces / 1 people"


@pytest.fixture
def make_pipe(monkeypatch, tmp_path):
    monkeypatch.setattr(core.face_identity, "FaceIdentifier", FakeIdentifier)
    pipes = []

    def make(**kw):
        (tmp_path / "faces").mkdir(exist_ok=True)
        cfg = AppConfig(enable_pose=False, enable_hands=False, enable_head=False,
                        known_faces_dir=str(tmp_path / "faces"), **kw)
        p = VisionPipeline(cfg)
        pipes.append(p)
        p.load_models()
        return p

    yield make
    for p in pipes:
        p.close()


def change(pipe, **kw):
    new = copy.deepcopy(pipe.cfg)
    for k, v in kw.items():
        setattr(new, k, v)
    pipe.apply_config(new)


def add_named_person(pipe):
    pipe.engine.persons[1] = _PersonState(1, 0.0)
    pipe.engine.add_name_vote(1, "Example")
    pipe.engine.add_name_vote(1, "Example")
    assert pipe.engine.person_name(1) == "Example"


def test_switching_off_stops_identification_and_forgets_names(make_pipe):
    p = make_pipe(face_identity=True)
    assert p.face_id is not None and p.status["identity"].startswith("online")
    add_named_person(p)
    change(p, face_identity=False)
    assert p.face_id is None
    assert p.status["identity"] == "disabled"
    assert p.engine.person_name(1) == "PERSON 001"


def test_switching_on_works_without_restart(make_pipe):
    p = make_pipe()
    assert p.face_id is None and p.status["identity"] == "disabled"
    change(p, face_identity=True)
    assert p.face_id is not None and p.status["identity"].startswith("online")


def test_changed_folder_is_reloaded_and_old_names_dropped(make_pipe, tmp_path):
    p = make_pipe(face_identity=True)
    add_named_person(p)
    (tmp_path / "other").mkdir()
    change(p, known_faces_dir=str(tmp_path / "other"))
    assert p.face_id.known_dir == str(tmp_path / "other")
    assert p.engine.person_name(1) == "PERSON 001"
    change(p, known_faces_dir=str(tmp_path / "missing"))
    assert p.face_id is None and p.status["identity"] == "error: folder missing missing"


def test_unrelated_change_keeps_identity_and_names(make_pipe):
    p = make_pipe(face_identity=True)
    add_named_person(p)
    before = p.face_id
    change(p, show_hud=False)
    assert p.face_id is before
    assert p.engine.person_name(1) == "Example"


@pytest.mark.parametrize("exc", [ImportError("no module"), SystemExit(), PermissionError("denied"),
                                 RuntimeError("unable to open model")])
def test_unusable_identity_is_reported_not_fatal(make_pipe, monkeypatch, exc):
    p = make_pipe()

    def fail(_dir):
        raise exc

    monkeypatch.setattr(core.face_identity, "FaceIdentifier", fail)
    change(p, face_identity=True)
    assert p.face_id is None
    assert p.status["identity"].startswith("error")


def test_unusable_folder_path_is_reported_not_fatal(make_pipe, tmp_path):
    p = make_pipe()
    change(p, face_identity=True, known_faces_dir=str(tmp_path / ("x" * 300)))    # "file name too long"
    assert p.face_id is None
    assert p.status["identity"].startswith("error")


@pytest.mark.parametrize("kind", ["rematched", "reacquired"])
def test_name_is_not_passed_on_when_an_id_is_matched_again(make_pipe, kind):
    p = make_pipe(face_identity=True)
    add_named_person(p)
    _, events = p.engine.process(1.0, [], [], [(1, kind)], None, None)      # may be somebody else now
    assert p.engine.person_name(1) == "PERSON 001"
    assert all("Example" not in ev.text for ev in events)
    p.engine.add_name_vote(1, "Other")
    p.engine.add_name_vote(1, "Other")
    assert p.engine.person_name(1) == "Other"
