"""Host-local controller exclusion and checks for reviewed Cartesian corridors."""
from contextlib import contextmanager
import fcntl
from ipaddress import IPv4Address
from math import ceil
import os
from pathlib import Path
import signal
import stat
from threading import Event

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import ArmError, checked_transform, transform


@contextmanager
def controller_lock(ip, *, root=None):
    """Serialize this user's sessions across repositories and configuration files."""
    try:
        controller = IPv4Address(ip)
    except (TypeError, ValueError) as error:
        raise ArmError("REAL_DEVICE_ID_REQUIRED", "expected an IPv4 controller address") from error
    if root is None:
        root = Path("/run/user") / str(os.getuid())
        root = root / "aidrol-arm" if root.is_dir() else Path(f"/tmp/aidrol-arm-{os.getuid()}")
    else:
        root = Path(root)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = root.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o022:
        raise ArmError("UNSAFE_CONTROLLER_LOCK_DIRECTORY")
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    with_directory = os.open(root, flags)
    try:
        fd = os.open(f"{controller}.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
                     0o600, dir_fd=with_directory)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise ArmError("UNSAFE_CONTROLLER_LOCK_FILE")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise ArmError("REAL_CONTROLLER_BUSY", str(controller)) from error
            yield
        finally:
            os.close(fd)
    finally:
        os.close(with_directory)


@contextmanager
def cancellation_signal():
    requested = Event()

    def cancel(signum, frame):
        requested.set()

    signals = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
    original = {signum: signal.signal(signum, cancel) for signum in signals}
    try:
        yield requested.is_set
    finally:
        for signum, handler in original.items():
            signal.signal(signum, handler)


def require_authorization(config_enabled, cli_enabled, *, canceled=None):
    if canceled is not None and canceled():
        raise ArmError("JOB_CANCELED")
    if config_enabled is not True or cli_enabled is not True:
        raise ArmError("REAL_MOTION_DISABLED", "configuration and current-run authorization are required")


def _configured_limits(motion):
    parameters = (motion.workspace_min_m, motion.workspace_max_m, motion.corridor_min_m,
                  motion.corridor_max_m, motion.minimum_tcp_z_m, motion.table_z_m,
                  motion.tool_envelope_radius_m, motion.tool_envelope_offset_m)
    if any(parameter is None for parameter in parameters):
        raise ArmError("MOTION_SAFETY_UNCONFIGURED", "Cartesian limits and tool envelope are required")
    return parameters


def check_pose(pose, config, *, contact=False, carrying=False):
    pose = checked_transform(pose)
    motion = config.motion
    workspace_min, workspace_max, corridor_min, corridor_max, tcp_floor, table_z, radius, offset = (
        _configured_limits(motion)
    )
    xyz = pose[:3, 3]
    if np.any(xyz < workspace_min) or np.any(xyz > workspace_max):
        raise ArmError("WORKSPACE_LIMIT")
    if np.any(xyz < corridor_min) or np.any(xyz > corridor_max):
        raise ArmError("CORRIDOR_LIMIT")
    if xyz[2] < tcp_floor:
        raise ArmError("TCP_MINIMUM_HEIGHT")
    center = xyz + pose[:3, :3] @ np.asarray(offset)
    lower, upper = np.maximum(workspace_min, corridor_min), np.minimum(workspace_max, corridor_max)
    # The corridor describes the occupied volume, including the mounted camera and fingers.
    if np.any(center - radius < lower) or np.any(center + radius > upper):
        raise ArmError("TOOL_ENVELOPE_LIMIT")
    allowance = motion.contact_allowance_m if contact else 0.
    if contact and (allowance is None or allowance <= 0):
        raise ArmError("CONTACT_PATH_UNAUTHORIZED")
    if center[2] - radius < table_z - allowance - 1e-9:
        raise ArmError("TOOL_TABLE_LIMIT")
    if carrying:
        radius, offset = motion.carried_envelope_radius_m, motion.carried_envelope_offset_m
        if radius is None and offset is None:
            return
        if radius is None or offset is None:
            raise ArmError("CARRIED_ENVELOPE_UNCONFIGURED")
        center = xyz + pose[:3, :3] @ np.asarray(offset)
        if np.any(center - radius < lower) or np.any(center + radius > upper):
            raise ArmError("CARRIED_ENVELOPE_LIMIT")
        if center[2] - radius < table_z - allowance - 1e-9:
            raise ArmError("CARRIED_TABLE_LIMIT")


def validate_path(waypoints, config, *, contact_last=False, contact_first=False, carrying=False):
    """Sample translation and shortest-angle orientation through the reviewed volume."""
    poses = [checked_transform(pose) for pose in waypoints]
    if not poses or ((contact_first or contact_last) and len(poses) < 2):
        raise ArmError("INVALID_PATH")
    if len(poses) == 1:
        check_pose(poses[0], config, carrying=carrying)
        return
    motion = config.motion
    for index, (start, end) in enumerate(zip(poses, poses[1:])):
        approach = contact_last and index == len(poses) - 2
        retreat = contact_first and index == 0
        delta = end[:3, 3] - start[:3, 3]
        rotvec = Rotation.from_matrix(start[:3, :3].T @ end[:3, :3]).as_rotvec()
        if approach or retreat:
            if (approach and retreat or np.linalg.norm(delta[:2]) > 1e-6
                    or np.linalg.norm(rotvec) > 1e-6
                    or (approach and delta[2] >= 0) or (retreat and delta[2] <= 0)):
                raise ArmError("CONTACT_PATH_INVALID", "expected a vertical approach or retreat")
            check_pose(start if approach else end, config, carrying=carrying)
        steps = max(1, ceil(np.linalg.norm(delta) / motion.path_step_m),
                    ceil(np.linalg.norm(rotvec) / motion.path_step_rad))
        for fraction in np.linspace(0., 1., steps + 1):
            sample = transform(start[:3, :3] @ Rotation.from_rotvec(fraction * rotvec).as_matrix(),
                               start[:3, 3] + fraction * delta)
            check_pose(sample, config, contact=approach or retreat, carrying=carrying)
