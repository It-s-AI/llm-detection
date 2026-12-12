import importlib.util
import sys
from pathlib import Path

import huggingface_hub
import pytest

spec = importlib.util.spec_from_file_location("miner_submit", Path("scripts/miner_submit.py"))
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)

HK = "5FHneW46xGXgs5mUiveU4sbTyGBzmstUspZC92UhjJM694ty"


class FakeApi:
    """Records what the upload does; ``existing`` is the repo's sn32_hotkeys.txt (None: no such file)."""

    def __init__(self, existing=None, tmp=None):
        self.existing, self.tmp, self.calls, self.commits = existing, tmp, [], []

    def __call__(self, token=None):
        return self

    def create_repo(self, repo, repo_type, private, exist_ok):
        self.calls.append(("create", private))

    def update_repo_settings(self, repo, private, repo_type):
        self.calls.append(("visibility", private))

    def hf_hub_download(self, repo, filename, repo_type):
        if self.existing is None:
            raise FileNotFoundError(filename)
        p = self.tmp / "hk.txt"
        p.write_text(self.existing)
        return str(p)

    def create_commit(self, repo_id, repo_type, operations, commit_message):
        self.commits.append({op.path_in_repo: op.path_or_fileobj for op in operations})
        return type("Info", (), {"oid": "c" * 40})()


@pytest.fixture
def bundle(tmp_path):
    p = tmp_path / "bundle.tar"
    p.write_bytes(b"x" * 10)
    return str(p)


def test_a_private_upload_lists_the_hotkey_in_the_same_commit(monkeypatch, tmp_path, bundle):
    api = FakeApi(tmp=tmp_path)
    monkeypatch.setattr(huggingface_hub, "HfApi", api)
    assert ms.upload("me/r", bundle, None, True, HK) == "c" * 40
    (files,) = api.commits
    assert set(files) == {"bundle.tar", "sn32_hotkeys.txt"}
    assert files["sn32_hotkeys.txt"] == f"{HK}\n".encode()
    assert ("visibility", True) in api.calls


def test_the_hotkeys_already_listed_are_kept(monkeypatch, tmp_path, bundle):
    api = FakeApi(existing=f"# mine\n5Old\n{HK}  # again\n", tmp=tmp_path)
    monkeypatch.setattr(huggingface_hub, "HfApi", api)
    ms.upload("me/r", bundle, None, True, HK)
    assert api.commits[0]["sn32_hotkeys.txt"].decode().splitlines() == ["# mine", "5Old", f"{HK}  # again"]
    api2 = FakeApi(existing="5Old\n", tmp=tmp_path)
    monkeypatch.setattr(huggingface_hub, "HfApi", api2)
    ms.upload("me/r", bundle, None, True, HK)
    assert api2.commits[0]["sn32_hotkeys.txt"] == f"5Old\n{HK}\n".encode()


def test_a_public_upload_has_no_hotkey_list(monkeypatch, tmp_path, bundle):
    api = FakeApi(tmp=tmp_path)
    monkeypatch.setattr(huggingface_hub, "HfApi", api)
    ms.upload("me/r", bundle, None, False)
    assert set(api.commits[0]) == {"bundle.tar"}


class FakeClient:
    def __init__(self, api, signer):
        pass

    def info(self):
        return {"private_repos": {"allowed": True, "share_with": "sn32"}}

    def submit_hf(self, commitment, hf_token, name):
        return {"submission_id": "sub-1", "state": "queued"}


def _publish(monkeypatch, bundle, *flags):
    made_public, uploads = [], []
    monkeypatch.setattr(ms, "MinerClient", FakeClient)
    monkeypatch.setattr(ms, "signer", lambda args: type("S", (), {"ss58_address": HK})())
    monkeypatch.setattr(ms, "upload", lambda *a: uploads.append(a) or "c" * 40)
    monkeypatch.setattr(ms, "commit_on_chain", lambda args, repo, commit: f"{repo}@{commit}")
    monkeypatch.setattr(ms, "make_public", lambda repo, token: made_public.append(repo))
    argv = ["miner_submit.py", "--api", "x", "publish", "--repo", "me/r", "--file", bundle, *flags]
    monkeypatch.setattr(sys, "argv", argv)
    assert ms.main() == 0
    return made_public, uploads


def test_keep_private_never_opens_the_repo_and_names_the_account(monkeypatch, capsys, bundle):
    made_public, uploads = _publish(monkeypatch, bundle, "--keep-private")
    assert made_public == []
    assert uploads[0][3:] == (True, HK)
    assert "'sn32'" in capsys.readouterr().err


def test_without_keep_private_the_paid_repo_is_opened(monkeypatch, bundle):
    made_public, uploads = _publish(monkeypatch, bundle)
    assert made_public == ["me/r"]
    assert uploads[0][3:] == (True, HK)
    made_public, uploads = _publish(monkeypatch, bundle, "--public")
    assert made_public == [] and uploads[0][3:] == (False, None)


def test_keep_private_is_refused_when_the_evaluator_reads_no_private_repos(monkeypatch, bundle):
    monkeypatch.setattr(FakeClient, "info", lambda self: {"private_repos": {"allowed": False}})
    with pytest.raises(SystemExit, match="does not read private repos"):
        _publish(monkeypatch, bundle, "--keep-private")
