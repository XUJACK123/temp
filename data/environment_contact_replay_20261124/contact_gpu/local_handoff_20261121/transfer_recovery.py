"""Transactional, local-Linux checkpoints for the seated transfer training job."""
import hashlib
import json
import os
from pathlib import Path
import tempfile


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix="."+path.name, delete=False) as fh:
        temporary = Path(fh.name)
        try:
            json.dump(value, fh, indent=2, allow_nan=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
        sync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def commit(folder, info):
    """Publish weights before their manifest. A crash leaves the last committed pair readable."""
    folder = Path(folder)
    update = info["update"]
    checkpoint = folder/f"recovery_{update:07d}.pt"
    os.link(folder/"policy.pt", checkpoint)
    with checkpoint.open("rb") as f:
        os.fsync(f.fileno())
    ep = info["episodes"]["getup"]
    manifest = dict(kind="saved_torque_ppo", sha256=digest(checkpoint), file=checkpoint.name,
                    environment_profile=info["environment_profile"], bundle_sha256=info["bundle_sha256"],
                    rise_reference_sha256=info["rise_reference_sha256"], update=update,
                    seed=info["seed"], samples=info["samples"], finish=ep["finish"], passed=ep["passed"],
                    handoffs=info["handoffs"], transfer_outcomes=info.get("transfer_outcomes",{}))
    save_json(checkpoint.with_suffix(".json"), manifest)
    for old in sorted(folder.glob("recovery_*.json"))[:-2]:
        old.unlink()
        old.with_suffix(".pt").unlink(missing_ok=True)


def latest(folder):
    for path in sorted(Path(folder).glob("recovery_*.json"),reverse=True):
        try:
            data = json.loads(path.read_bytes())
            weights = path.parent/data["file"]
            if digest(weights) == data["sha256"]:
                return path, weights, data
        except (FileNotFoundError, KeyError, ValueError):
            continue
    return None
