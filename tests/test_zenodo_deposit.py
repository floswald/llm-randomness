import importlib.util
import json
import os
import zipfile
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "zenodo_deposit", Path(__file__).resolve().parent.parent / "scripts" / "zenodo_deposit.py")
zd = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(zd)


def make_tree(root: Path) -> None:
    (root / "src" / "pkg").mkdir(parents=True)
    (root / "src" / "pkg" / "a.py").write_text("print(1)\n")
    (root / "src" / "pkg" / "__pycache__").mkdir()
    (root / "src" / "pkg" / "__pycache__" / "a.cpython-313.pyc").write_bytes(b"x")
    (root / "src" / ".DS_Store").write_bytes(b"x")
    (root / "data" / "models" / "m").mkdir(parents=True)
    (root / "data" / "models" / "m" / "w.bin").write_bytes(b"\0" * 10)
    (root / "data" / "x.csv").write_text("a,b\n1,2\n")
    (root / "README.md").write_text("# hi\n")


def test_zip_selection_and_excludes(tmp_path):
    make_tree(tmp_path)
    spec = {"prefix": "pkg/", "include": ["data", "README.md"], "exclude": ["data/models"]}
    names = [arc for _, arc in zd.zip_members(spec, tmp_path)]
    assert names == ["pkg/README.md", "pkg/data/x.csv"]
    code = [arc for _, arc in zd.zip_members({"include": ["src"]}, tmp_path)]
    assert code == ["src/pkg/a.py"]  # no __pycache__, no .DS_Store


def test_zip_is_deterministic(tmp_path):
    make_tree(tmp_path)
    members = zd.zip_members({"include": ["src", "data"]}, tmp_path)
    a, b = tmp_path / "out" / "a.zip", tmp_path / "out" / "b.zip"
    zd.build_zip(a, members, compress=True)
    for p, _ in members:  # touching the inputs must not change the zip
        os.utime(p, (1e9, 1e9))
    zd.build_zip(b, members, compress=True)
    assert a.read_bytes() == b.read_bytes()
    with zipfile.ZipFile(a) as z:
        assert z.read("src/pkg/a.py") == b"print(1)\n"


def test_dir_entry_must_be_flat(tmp_path):
    make_tree(tmp_path)
    dep = {"name": "w", "files": [{"dir": "data/models"}]}
    with pytest.raises(SystemExit):
        zd.resolve_files(dep, {"build_dir": "b"}, tmp_path, build=False)
    dep = {"name": "w", "files": [{"dir": "data/models/m"}]}
    got = zd.resolve_files(dep, {"build_dir": "b"}, tmp_path, build=False)
    assert [f["name"] for f in got] == ["w.bin"]


def test_placeholders():
    md = {"title": "t", "related_identifiers": [
        {"identifier": "{{deposit:a:doi}}"}, {"identifier": "{{deposit:b:doi}}"}, {"identifier": "x"}]}
    out = zd.resolve_placeholders(md, {"a": "10.5281/zenodo.1"}.get)
    assert out["related_identifiers"] == [{"identifier": "10.5281/zenodo.1"}, {"identifier": "x"}]


def test_plan_compares_md5(tmp_path):
    f1, f2 = tmp_path / "one", tmp_path / "two"
    f1.write_text("same")
    f2.write_text("changed")
    local = [{"name": "one", "path": f1, "exists": True}, {"name": "two", "path": f2, "exists": True}]
    remote = {"one": {"checksum": "md5:" + zd.md5(f1)}, "two": {"checksum": "md5:0"}, "old": {}}
    upload, same, missing, extra = zd.plan(local, remote)
    assert [f["name"] for f in upload] == ["two"]
    assert [f["name"] for f in same] == ["one"]
    assert extra == ["old"]


def test_config_is_valid():
    cfg = zd.load_config(zd.DEFAULT_CONFIG)
    for dep in cfg["deposits"].values():
        json.loads((zd.ROOT / dep["metadata"]).read_text())


def test_dir_entry_rename_and_exclude_subfolder(tmp_path):
    d = tmp_path / "m"
    (d / "logs").mkdir(parents=True)
    (d / "logs" / "a.log").write_text("x")
    (d / "README.md").write_text("card")
    (d / "w.bin").write_bytes(b"0")
    dep = {"name": "w", "files": [{"dir": "m", "exclude": ["logs"], "rename": {"README.md": "MODEL_CARD.md"}}]}
    got = zd.resolve_files(dep, {"build_dir": "b"}, tmp_path, build=False)
    assert [f["name"] for f in got] == ["MODEL_CARD.md", "w.bin"]


def test_md5_cache_stays_out_of_source_dirs(tmp_path, monkeypatch):
    f = tmp_path / "src" / "x.bin"
    f.parent.mkdir()
    f.write_bytes(b"abc")
    monkeypatch.setattr(zd, "MD5_CACHE_DIR", tmp_path / "build" / ".md5")
    assert zd.md5(f) == zd.md5(f) == "900150983cd24fb0d6963f7d28e17f72"
    assert [p.name for p in f.parent.iterdir()] == ["x.bin"]


def test_quota_check(tmp_path):
    f = tmp_path / "big"
    f.write_bytes(b"0" * 100)
    local = [{"name": "big", "path": f, "exists": True}]
    zd.check_quota({"name": "d", "quota_bytes": 100}, local, ignore=False)  # at the limit: fine
    with pytest.raises(SystemExit):
        zd.check_quota({"name": "d", "quota_bytes": 99}, local, ignore=False)
    zd.check_quota({"name": "d", "quota_bytes": 99}, local, ignore=True)  # only warns
