import hashlib
import zipfile

import pytest

from brain_tumor.data import download
from brain_tumor.exceptions import DataDownloadError
from helpers import write_fake_mat


class FakeResponse:
    def __init__(self, payload=None, content=b""):
        self._payload, self._content = payload, content

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload

    def iter_content(self, n):
        yield self._content

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


def make_zip(path, inner):
    with zipfile.ZipFile(path, "w") as z:
        z.write(inner, arcname=inner.name)
    return path.read_bytes()


def test_extract_archives_including_nested(tmp_path):
    mat = write_fake_mat(tmp_path / "src" / "1.mat", "P1", 1, size=16)
    inner_zip = tmp_path / "inner.zip"
    make_zip(inner_zip, mat)
    raw = tmp_path / "raw"
    raw.mkdir()
    with zipfile.ZipFile(raw / "outer.zip", "w") as z:
        z.write(inner_zip, arcname="inner.zip")
    assert download.extract_archives(raw, tmp_path / "mats") == 1


def test_extract_rejects_corrupt_zip(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "bad.zip").write_bytes(b"nope")
    with pytest.raises(DataDownloadError, match="Not a valid zip"):
        download.extract_archives(raw, tmp_path / "mats")


def test_md5(tmp_path):
    p = tmp_path / "f"
    p.write_bytes(b"abc")
    assert download.md5sum(p) == hashlib.md5(b"abc").hexdigest()


def test_download_verifies_checksum_and_skips_existing(tmp_path, monkeypatch):
    import requests

    payload = b"hello-bytes"
    good = hashlib.md5(payload).hexdigest()
    meta = {"files": [{"name": "a.zip", "download_url": "http://x/a", "size": 11, "computed_md5": good}]}
    calls = []

    def fake_get(url, **kw):
        calls.append(url)
        return FakeResponse(payload=meta) if url == download.FIGSHARE_API_URL else FakeResponse(content=payload)

    monkeypatch.setattr(requests, "get", fake_get)
    out = download.download_figshare(tmp_path)
    assert (tmp_path / "a.zip").read_bytes() == payload and len(out) == 1
    n = len(calls)
    download.download_figshare(tmp_path)  # second run: file present with right md5 -> only the API call
    assert len(calls) == n + 1


def test_download_checksum_mismatch_removes_file(tmp_path, monkeypatch):
    import requests

    meta = {"files": [{"name": "a.zip", "download_url": "http://x/a", "size": 1, "computed_md5": "0" * 32}]}
    monkeypatch.setattr(
        requests, "get", lambda url, **kw: FakeResponse(payload=meta) if "api" in url else FakeResponse(content=b"x")
    )
    with pytest.raises(DataDownloadError, match="Checksum mismatch"):
        download.download_figshare(tmp_path)
    assert not (tmp_path / "a.zip").exists()


def test_download_network_failure_is_wrapped(tmp_path, monkeypatch):
    import requests

    def boom(*a, **k):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(requests, "get", boom)
    with pytest.raises(DataDownloadError, match="Figshare file list"):
        download.download_figshare(tmp_path)
