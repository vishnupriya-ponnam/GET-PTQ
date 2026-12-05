"""Build manifests (what defines cached ONNX/engine files) and run manifests (what happened in one run).

The build manifest is validated every time a work directory is reused: a mismatch in the model,
weights, calibration set, software versions or GPU is an error, so stale artifacts are never
reused just because their file names match.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
import platform
import subprocess
import sys

BUILD_MANIFEST = "build_manifest.json"
BUILD_SCHEMA = 1


class ManifestMismatch(RuntimeError):
    pass


RUN_LOCK = ".run.lock"


@contextmanager
def acquire_run_lock(work_dir: str):
    """Hold an OS lock while preparing cached artifacts; crashes release it automatically.

    Keep the lock inode in place: unlinking a stale pathname lets two contenders lock different files.
    Metadata is diagnostic only, never evidence that an OS lock may be stolen. The shared filesystem
    must support advisory flock locks; verify this on the target shared filesystem.
    """
    import fcntl
    import socket
    import time
    os.makedirs(work_dir, exist_ok=True)
    path = os.path.join(work_dir, RUN_LOCK)
    with open(path, "a+") as f:
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            f.seek(0)
            holder = f.read().strip() or "metadata not yet written"
            raise ManifestMismatch(
                f"work directory {work_dir} is in use by another run ({holder}). "
                "Use a different --work_dir or wait for the other run to finish. "
                "Do not delete an active .run.lock file.") from exc
        try:
            f.seek(0)
            f.truncate()
            json.dump({"host": socket.gethostname(), "pid": os.getpid(),
                       "slurm_job": os.environ.get("SLURM_JOB_ID"),
                       "started": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
            f.flush()
            yield path
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def _versions() -> dict:
    v = {"python": platform.python_version()}
    for mod in ("torch", "tensorrt", "modelopt", "onnx", "numpy"):
        try:
            v[mod] = __import__(mod).__version__
        except Exception:
            v[mod] = None
    return v


def _gpu() -> dict:
    try:
        import torch
        if torch.cuda.is_available():
            return {"name": torch.cuda.get_device_name(0),
                    "compute_capability": ".".join(map(str, torch.cuda.get_device_capability(0)))}
    except Exception:
        pass
    return {"name": None, "compute_capability": None}


def code_identity(repo_dir: str | None = None) -> dict:
    """Commit of this repo plus a hash of any uncommitted or untracked changes under get_ptq/ and scripts/."""
    repo_dir = repo_dir or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    def git(*a):
        r = subprocess.run(["git", "-C", repo_dir, *a], capture_output=True, text=True)
        return r.stdout if r.returncode == 0 else None
    head = git("rev-parse", "HEAD")
    diff = git("diff", "HEAD", "--", "get_ptq", "scripts")
    untracked = git("ls-files", "--others", "--exclude-standard", "--", "get_ptq", "scripts")
    untracked_h = hashlib.sha256()
    has_untracked = False
    if untracked:
        for rel in sorted(line.strip() for line in untracked.splitlines() if line.strip()):
            full = os.path.join(repo_dir, rel)
            if os.path.isfile(full):
                has_untracked = True
                untracked_h.update(rel.encode() + b"\0")
                with open(full, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        untracked_h.update(chunk)
    return {
        "commit": head.strip() if head else None,
        "uncommitted_diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else None,
        **({"untracked_sha256": untracked_h.hexdigest()} if has_untracked else {}),
    }


def deployment_source_sha256(repo_dir: str | None = None) -> str:
    """Content hash of the code that determines ONNX/Q-DQ/engine artifacts (not git state, not figures/reports)."""
    repo_dir = repo_dir or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    files = []
    models = os.path.join(repo_dir, "get_ptq", "models")
    for root, _, fns in os.walk(models):
        for fn in fns:
            if fn.endswith((".py", ".yaml")):
                files.append(os.path.join(root, fn))
    for fn in ("quantize.py", "trt_engine.py", "data.py", "experiments.py"):
        files.append(os.path.join(repo_dir, "get_ptq", fn))
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(os.path.relpath(f, repo_dir).encode() + b"\0")
        with open(f, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()


def array_sha256(arr) -> str:
    """Hash of dtype, shape and raw bytes of a calibration array."""
    import numpy as np
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(f"{a.dtype}|{a.shape}".encode())
    h.update(a.tobytes())
    return h.hexdigest()


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def seal_artifact(path: str) -> None:
    """Record the content hash of a freshly built cached artifact (path + '.sha256')."""
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise ManifestMismatch(f"artifact {path} is missing or empty after build")
    tmp = path + ".sha256.tmp"
    with open(tmp, "w") as f:
        f.write(_file_sha256(path))
    os.replace(tmp, path + ".sha256")


def verify_artifact(path: str) -> None:
    """On reuse, the artifact must match the hash recorded when it was built (fail closed if unsealed)."""
    side = path + ".sha256"
    if not os.path.isfile(side):
        raise ManifestMismatch(f"cached artifact {path} has no recorded hash (built by an older version or "
                               "interrupted); delete it or use a fresh work directory")
    recorded = open(side).read().strip()
    actual = _file_sha256(path)
    if actual != recorded:
        import time as _t
        fmt = lambda p: _t.strftime("%Y-%m-%d %H:%M:%S", _t.localtime(os.path.getmtime(p)))
        raise ManifestMismatch(
            f"cached artifact {path} does not match its recorded hash (corrupt or modified): "
            f"file sha256={actual[:16]}.. size={os.path.getsize(path)} modified {fmt(path)}; "
            f"recorded sha256={recorded[:16]}.. written {fmt(side)}. "
            "The bytes differ; timestamps alone do not identify the writer. Use a fresh work directory.")


def build_identity(adapter, calib_ids, calib_method: str, seed: int, opset: int, n_calib: int,
                   configs: dict, extra: dict | None = None, int8_variant: str = "none") -> dict:
    """Everything that determines the cached ONNX/engine files."""
    from .quantize import autocast_calibration_policy
    return {
        "schema": BUILD_SCHEMA,
        "model": adapter.identity(),
        "stages": [{"name": s.name, "inputs": [(t.name, list(t.shape), t.dtype) for t in s.inputs],
                    "outputs": [(t.name, list(t.shape), t.dtype) for t in s.outputs],
                    "float_exceptions": list(s.float_exceptions)} for s in adapter.stages],
        "calibration": {"method": calib_method, "seed": seed, "n": n_calib, "ids": list(calib_ids),
                        "fp16_selection": autocast_calibration_policy(adapter.stages, len(calib_ids)),
                        **({"int8_variant": int8_variant} if int8_variant != "none" else {})},
        "opset": opset,
        "software": _versions(),
        "gpu": _gpu(),
        "deployment_source_sha256": deployment_source_sha256(),
        "recipes": {k: list(v) for k, v in configs.items()},  # positional stage mapping is recorded
    } | (extra or {})


# fields compared on reuse (code identity and recipe set may change between runs of the same build)
_COMPARE_KEYS = ("schema", "model", "stages", "calibration", "opset", "software", "gpu",
                 "split_file", "calibration_data_sha256", "deployment_source_sha256")


def _diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            yield from _diff(a.get(k), b.get(k), f"{path}/{k}")
    elif a != b:
        yield f"{path}: cached={a!r} now={b!r}"


def check_or_write(work_dir: str, identity: dict, log=print) -> None:
    """Write the manifest on first use; on reuse raise ManifestMismatch listing every difference."""
    os.makedirs(work_dir, exist_ok=True)
    path = os.path.join(work_dir, BUILD_MANIFEST)
    if not os.path.isfile(path):
        has_old = any(os.path.isdir(os.path.join(work_dir, d)) and os.listdir(os.path.join(work_dir, d))
                      for d in ("onnx", "engines", "calib"))
        if has_old:
            raise ManifestMismatch(
                f"{work_dir} has cached artifacts but no {BUILD_MANIFEST} (built by an older version, "
                "provenance unknown). Use a fresh work directory.")
        _write(path, identity)
        return
    cached = json.load(open(path))
    now = json.loads(json.dumps(identity))  # normalise tuples to lists
    diffs = [d for k in _COMPARE_KEYS for d in _diff(cached.get(k), now.get(k), f"/{k}")]
    if diffs:
        raise ManifestMismatch("cached artifacts do not match this run:\n  " + "\n  ".join(diffs[:20]) +
                               f"\nUse a fresh work directory or delete {work_dir}.")
    # Verify any pre-existing engine files are non-empty (reject zero-byte truncated crash leftovers)
    eng_dir = os.path.join(work_dir, "engines")
    if os.path.isdir(eng_dir):
        for fn in os.listdir(eng_dir):
            fp = os.path.join(eng_dir, fn)
            if fn.endswith(".engine") and os.path.isfile(fp) and os.path.getsize(fp) == 0:
                raise ManifestMismatch(f"corrupt 0-byte cached engine {fp}; delete it or use a fresh work_dir.")
    # recipe additions are fine (new configs build new engines); record them
    cached["recipes"] = {**cached.get("recipes", {}), **now.get("recipes", {})}
    _write(path, cached)
    log(f"Reusing validated cache in {work_dir}")


def _write(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True, default=str)
    os.replace(tmp, path)


def write_run_manifest(out_dir: str, info: dict) -> str:
    info = {**info, "code": code_identity(), "argv": sys.argv, "software": _versions(), "gpu": _gpu()}
    path = os.path.join(out_dir, "run_manifest.json")
    _write(path, info)
    return path
