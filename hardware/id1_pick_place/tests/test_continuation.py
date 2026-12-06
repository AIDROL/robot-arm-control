from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from arm.config import Calibration, Camera, Robot, offline_config
from arm.geometry import ArmError
from arm.pick_place import PickRecord

RUN_ID = "20261130T073000Z-0123456789"


def test_save_validate_and_claim_once(tmp_path):
    from arm.continuation import claim_pick_record, load_pick_record, save_pick_record

    directory, config, record = fixture(tmp_path)
    save_pick_record(directory, RUN_ID, config, record)
    saved = load_pick_record(tmp_path, RUN_ID, config)
    assert saved.record.to_dict() == record.to_dict()
    claim_pick_record(tmp_path, RUN_ID, config, saved)
    with pytest.raises(ArmError, match="PICK_RECORD_ALREADY_CLAIMED"):
        claim_pick_record(tmp_path, RUN_ID, config, saved)
    with pytest.raises(ArmError, match="PICK_RECORD_ALREADY_CLAIMED"):
        load_pick_record(tmp_path, RUN_ID, config)


def test_continuation_rejects_wrong_config_or_stale_record(tmp_path):
    from arm.continuation import load_pick_record, save_pick_record

    directory, config, record = fixture(tmp_path)
    written = datetime.now(timezone.utc) - timedelta(seconds=10)
    save_pick_record(directory, RUN_ID, config, record, now=written)
    with pytest.raises(ArmError, match="PICK_RECORD_EXPIRED"):
        load_pick_record(tmp_path, RUN_ID, config,
                         now=written + timedelta(seconds=config.placement.pick_record_max_age_s + 1))
    changed = config.model_copy(update={"camera": Camera(serial="5678")})
    with pytest.raises(ArmError, match="PICK_RECORD_CONFIG_MISMATCH"):
        load_pick_record(tmp_path, RUN_ID, changed)


def test_continuation_rejects_traversal_and_changed_record(tmp_path):
    from arm.continuation import claim_pick_record, load_pick_record, save_pick_record

    directory, config, record = fixture(tmp_path)
    with pytest.raises(ArmError, match="INVALID_PICK_RUN_ID"):
        load_pick_record(tmp_path, "../" + RUN_ID, config)
    save_pick_record(directory, RUN_ID, config, record)
    saved = load_pick_record(tmp_path, RUN_ID, config)
    (directory / "pick-record.json").unlink()
    save_pick_record(directory, RUN_ID, config, replace(record, gripper_mm=29.))
    with pytest.raises(ArmError, match="PICK_RECORD_CHANGED"):
        claim_pick_record(tmp_path, RUN_ID, config, saved)


def fixture(tmp_path):
    directory = tmp_path / RUN_ID
    directory.mkdir(mode=0o700)
    config = offline_config()
    config = config.model_copy(update={
        "robot": Robot(ip="192.0.2.10"),
        "camera": Camera(serial="1234"),
        "calibration": Calibration(**{**config.calibration.model_dump(), "calibration_source": "measured"}),
    })
    return directory, config, PickRecord(7, np.eye(4), np.eye(4), np.eye(4), np.zeros(7), 30.)
