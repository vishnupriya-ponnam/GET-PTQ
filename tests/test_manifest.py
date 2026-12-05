import pytest

from get_ptq.manifest import ManifestMismatch, check_or_write


def _id(**kw):
    base = {"schema": 1, "model": {"model": "gms", "mapper_ckpt": {"sha256": "aa"}},
            "stages": [{"name": "encoder"}], "calibration": {"ids": ["a", "b"], "seed": 0},
            "opset": 17, "software": {"tensorrt": "11.4"}, "gpu": {"name": "T4"}, "recipes": {"fp32": ["x"]}}
    base.update(kw)
    return base


def test_run_lock_refuses_a_second_run_and_replaces_a_dead_one(tmp_path, monkeypatch):
    """Lock ownership comes from the OS, never a stale PID or Slurm-state guess."""
    import json
    import os
    from get_ptq import manifest
    w = str(tmp_path / "w")
    with manifest.acquire_run_lock(w) as lock:
        with pytest.raises(manifest.ManifestMismatch, match="in use by another run"):
            with manifest.acquire_run_lock(w):
                pass
    # Metadata from a dead job on another host does not block the next legitimate run.
    with open(lock, "w") as f:
        json.dump({"host": "elsewhere", "pid": 1, "slurm_job": "old-job"}, f)
    with manifest.acquire_run_lock(w):
        assert json.load(open(lock))["pid"] == os.getpid()
    assert os.path.isfile(lock)  # Never unlink: all contenders must lock the same inode.


def test_first_use_writes_then_reuse_validates(tmp_path):
    check_or_write(str(tmp_path), _id(), log=lambda *a: None)
    check_or_write(str(tmp_path), _id(recipes={"fp16": ["y"]}), log=lambda *a: None)   # new recipe: fine


@pytest.mark.parametrize("change", [
    {"model": {"model": "gms", "mapper_ckpt": {"sha256": "bb"}}},
    {"calibration": {"ids": ["a", "c"], "seed": 0}},
    {"software": {"tensorrt": "10.13"}},
    {"gpu": {"name": "A100"}},
])
def test_mismatch_is_an_error(tmp_path, change):
    check_or_write(str(tmp_path), _id(), log=lambda *a: None)
    with pytest.raises(ManifestMismatch):
        check_or_write(str(tmp_path), _id(**change), log=lambda *a: None)


def test_old_cache_without_manifest_is_refused(tmp_path):
    (tmp_path / "engines").mkdir()
    (tmp_path / "engines" / "x.engine").write_bytes(b"0")
    with pytest.raises(ManifestMismatch, match="provenance unknown"):
        check_or_write(str(tmp_path), _id(), log=lambda *a: None)
