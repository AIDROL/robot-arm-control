"""Local, single-use handoff between a verified pick and a later place command."""
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
from uuid import uuid4

from . import PLATFORM_COMMIT
from .geometry import ArmError
from .pick_place import PickRecord

_RECORD = "pick-record.json"
_CLAIM = "pick-record.claimed"


@dataclass(frozen=True)
class SavedPick:
    record: PickRecord
    digest: str


def _run_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{10}", value, flags=re.ASCII):
        raise ArmError("INVALID_PICK_RUN_ID")
    return value


@contextmanager
def _private_directory(directory):
    try:
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as error:
        raise ArmError("PICK_RECORD_DIRECTORY_UNAVAILABLE", str(directory)) from error
    try:
        info = os.fstat(fd)
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ArmError("PICK_RECORD_DIRECTORY_UNSAFE")
        yield fd
    finally:
        os.close(fd)


def _metadata(config):
    config.verify_measured_calibration()
    if not config.robot_ip or not config.camera.serial:
        raise ArmError("PICK_RECORD_DEVICE_IDS_REQUIRED")
    encoded = json.dumps(config.model_dump(mode="json"), sort_keys=True, allow_nan=False).encode()
    return {"config_sha256": sha256(encoded).hexdigest(), "controller_ip": config.robot_ip,
            "camera_serial": config.camera.serial, "calibration_id": config.calibration.calibration_id,
            "platform_commit": PLATFORM_COMMIT}


def _timestamp(now):
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None or now.utcoffset() is None:
        raise ArmError("PICK_RECORD_TIMESTAMP_INVALID")
    return now.astimezone(timezone.utc)


def _write_file(fd, name, data):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    with os.fdopen(os.open(name, flags, 0o600, dir_fd=fd), "wb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())


def save_pick_record(directory, run_id, config, record, *, now=None):
    """Publish a complete record atomically, without replacing a prior record."""
    run_id = _run_id(run_id)
    directory = Path(directory)
    if directory.name != run_id:
        raise ArmError("PICK_RECORD_DIRECTORY_MISMATCH")
    payload = record.to_dict()
    PickRecord.from_dict(payload)
    data = {"version": 1, "pick_run_id": run_id, "recorded_at": _timestamp(now).isoformat(),
            "binding": _metadata(config), "grasp_verified": True, "pick": payload}
    encoded = json.dumps(data, allow_nan=False, sort_keys=True).encode()
    with _private_directory(directory) as fd:
        temporary = f".pick-record-{uuid4().hex}.tmp"
        try:
            _write_file(fd, temporary, encoded)
            try:
                os.link(temporary, _RECORD, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
            except FileExistsError as error:
                raise ArmError("PICK_RECORD_ALREADY_EXISTS") from error
        finally:
            try:
                os.unlink(temporary, dir_fd=fd)
            except FileNotFoundError:
                pass
        os.fsync(fd)


def _read_pick_record(fd, run_id, config, now):
    try:
        os.stat(_CLAIM, dir_fd=fd, follow_symlinks=False)
    except FileNotFoundError:
        pass
    else:
        raise ArmError("PICK_RECORD_ALREADY_CLAIMED")
    try:
        record_fd = os.open(_RECORD, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    except OSError as error:
        raise ArmError("PICK_RECORD_UNAVAILABLE") from error
    with os.fdopen(record_fd, "rb") as file:
        info = os.fstat(file.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ArmError("PICK_RECORD_FILE_UNSAFE")
        raw = file.read(65537)
    if len(raw) > 65536:
        raise ArmError("INVALID_PICK_RECORD")
    try:
        data = json.loads(raw)
        if (not isinstance(data, dict)
                or set(data) != {"version", "pick_run_id", "recorded_at", "binding", "grasp_verified", "pick"}
                or data["version"] != 1 or data["pick_run_id"] != run_id or data["grasp_verified"] is not True):
            raise ValueError("record metadata")
        recorded = datetime.fromisoformat(data["recorded_at"])
        if recorded.tzinfo is None or recorded.utcoffset() is None:
            raise ValueError("timestamp timezone")
    except (TypeError, ValueError) as error:
        raise ArmError("INVALID_PICK_RECORD") from error
    if data["binding"] != _metadata(config):
        raise ArmError("PICK_RECORD_CONFIG_MISMATCH")
    age = (now - recorded).total_seconds()
    if not 0 <= age <= config.placement.pick_record_max_age_s:
        raise ArmError("PICK_RECORD_EXPIRED")
    return SavedPick(PickRecord.from_dict(data["pick"]), sha256(raw).hexdigest())


def load_pick_record(logs, run_id, config, *, now=None):
    run_id = _run_id(run_id)
    with _private_directory(Path(logs) / run_id) as fd:
        return _read_pick_record(fd, run_id, config, _timestamp(now))


def claim_pick_record(logs, run_id, config, saved, *, now=None):
    """Call only with the controller locked, after revalidating the physical hold."""
    run_id = _run_id(run_id)
    stamp = _timestamp(now)
    with _private_directory(Path(logs) / run_id) as fd:
        current = _read_pick_record(fd, run_id, config, stamp)
        if saved.digest != current.digest:
            raise ArmError("PICK_RECORD_CHANGED")
        try:
            _write_file(fd, _CLAIM, f"{stamp.isoformat()} {current.digest}\n".encode())
        except FileExistsError as error:
            raise ArmError("PICK_RECORD_ALREADY_CLAIMED") from error
        os.fsync(fd)
