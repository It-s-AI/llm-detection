"""harness_detector/run.py installs the bundle's wheels: requirements.txt may only name plain requirements."""

import importlib.util
from pathlib import Path

import pytest

RUN = Path(__file__).resolve().parents[2] / "harness_detector" / "run.py"


def _harness(monkeypatch, sub):
    monkeypatch.setenv("HUMEVAL_SUB", str(sub))
    spec = importlib.util.spec_from_file_location("harness_detector_run", RUN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("line", ["torch", "numpy==1.26.4", "scikit-learn>=1.3,<2", "transformers[torch] ~= 4.40",
                                  "zope.interface", 'foo; python_version >= "3.10"', "bar  # a comment"])
def test_plain_requirements_are_kept(tmp_path, monkeypatch, line):
    (tmp_path / "requirements.txt").write_text(f"# deps\n\n{line}\n")
    assert len(_harness(monkeypatch, tmp_path).requirement_lines(tmp_path / "requirements.txt")) == 1


@pytest.mark.parametrize("line", ["./data/model-1.0.tar.gz", "/sub/data/x-1.0-py3-none-any.whl", "-e /sub/pkg",
                                  "--find-links /sub/data", "--no-binary :all:", "-r other.txt",
                                  "pkg @ file:///sub/data/x.whl", "https://example.org/x.whl", "data/x.zip",
                                  "foo ; --find-links data", "foo \\", "${HOME}/x"])
def test_anything_but_a_plain_requirement_is_refused(tmp_path, monkeypatch, line):
    (tmp_path / "requirements.txt").write_text(f"torch\n{line}\n")
    with pytest.raises(ValueError):
        _harness(monkeypatch, tmp_path).requirement_lines(tmp_path / "requirements.txt")


def test_install_passes_names_not_the_file(tmp_path, monkeypatch):
    (tmp_path / "wheels").mkdir()
    (tmp_path / "wheels" / "a-1.0-py3-none-any.whl").write_bytes(b"")
    (tmp_path / "requirements.txt").write_text("a==1.0\n")
    h = _harness(monkeypatch, tmp_path)
    seen = {}
    monkeypatch.setattr(h.subprocess, "run", lambda cmd, **kw: seen.update(cmd=cmd, **kw))
    monkeypatch.setenv("HUMEVAL_SITE", str(tmp_path / "site"))
    h.install_wheels({})
    assert "-r" not in seen["cmd"] and seen["cmd"][-2:] == ["--", "a==1.0"]
    assert not any(Path(seen["cwd"]).iterdir())
