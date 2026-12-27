"""Hikrobot MVS acquisition and OpenCV conversion."""
import ctypes as ct
import os
import sys
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

mvs = Path(os.environ.get("MVCAM_SDK_PATH", "/opt/MVS"))
if (mvs / "lib/64/libMvCameraControl.so").is_file():
    os.environ.setdefault("MVCAM_COMMON_RUNENV", str(mvs / "lib"))
    sys.path.append(str(mvs / "Samples/64/Python/MvImport"))
root = os.getenv("MVCAM_COMMON_RUNENV")
if root:
    wrapper = str(Path(root) / "Samples" / "Python" / "MvImport")
    if wrapper not in sys.path:
        sys.path.append(wrapper)

from MvCameraControl_class import MvCamera
import CameraParams_const as const
import CameraParams_header as params
import PixelType_header as pixel
from MvErrorDefine_const import MV_E_NODATA


def _check(code, operation):
    if code:
        raise RuntimeError(f"{operation} failed (MVS 0x{code & 0xffffffff:08X})")


# Each camera has its own handle. Initialization belongs to the process.
_users = 0
_runtime_lock = Lock()


def _acquire_sdk():
    global _users
    with _runtime_lock:
        if _users == 0:
            _check(MvCamera.MV_CC_Initialize(), "Initialize")
        _users += 1


def _release_sdk():
    global _users
    with _runtime_lock:
        _users -= 1
        if _users == 0:
            _check(MvCamera.MV_CC_Finalize(), "Finalize")


def _call(method, *args):
    _check(method(*args), method.__name__)


def _to_bgr(frame):
    info = frame.stFrameInfo
    width, height = info.nWidth, info.nHeight
    kind = info.enPixelType
    formats = {
        pixel.PixelType_Gvsp_Mono8: (1, cv2.COLOR_GRAY2BGR),
        pixel.PixelType_Gvsp_BayerRG8: (1, cv2.COLOR_BayerRGGB2BGR),
        pixel.PixelType_Gvsp_BayerBG8: (1, cv2.COLOR_BayerBGGR2BGR),
        pixel.PixelType_Gvsp_BayerGR8: (1, cv2.COLOR_BayerGRBG2BGR),
        pixel.PixelType_Gvsp_BayerGB8: (1, cv2.COLOR_BayerGBRG2BGR),
        pixel.PixelType_Gvsp_RGB8_Packed: (3, cv2.COLOR_RGB2BGR),
        pixel.PixelType_Gvsp_BGR8_Packed: (3, None),
    }
    if kind not in formats:
        raise ValueError(f"Unsupported PixelFormat 0x{kind:08X}. Select Mono8, "
                         "Bayer8, RGB8 or BGR8 in MVS.")
    channels, conversion = formats[kind]
    size = width * height * channels
    if not frame.pBufAddr or not size or info.nFrameLen != size:
        raise ValueError("Expected one tightly packed image without chunk data.")
    data = np.ctypeslib.as_array(ct.cast(frame.pBufAddr, ct.POINTER(ct.c_ubyte)),
                                shape=(size,))
    shape = (height, width) if channels == 1 else (height, width, channels)
    image = data.reshape(shape)
    # Both branches return memory independent of the borrowed SDK buffer.
    return image.copy() if conversion is None else cv2.cvtColor(image, conversion)


@dataclass(frozen=True)
class FrameInfo:
    """Metadata copied from MVS. Timestamp is raw device ticks."""
    frame_id: int
    timestamp: int
    width: int
    height: int
    pixel_format: int  # Original MVS pixel type, before BGR conversion.


class HikCapture:
    """Open a USB3 Vision or GigE Vision camera by enumeration index."""

    def __init__(self, index=0, *, exposure_us=None, auto_gain=None,
                 auto_exposure=None, gain=None, software_trigger=False):
        if auto_exposure and exposure_us is not None:
            raise ValueError("Choose auto_exposure=True or a manual exposure_us")
        if auto_gain and gain is not None:
            raise ValueError("Choose auto_gain=True or a manual gain")
        self._resources = ExitStack()
        self._lock = Lock()
        self._open = False
        self._software_trigger = software_trigger
        with ExitStack() as setup:
            _acquire_sdk()
            setup.callback(_release_sdk)
            devices = params.MV_CC_DEVICE_INFO_LIST()
            _call(MvCamera.MV_CC_EnumDevices, const.MV_USB_DEVICE | const.MV_GIGE_DEVICE,
                  devices)
            if not 0 <= index < devices.nDeviceNum:
                raise IndexError(f"Camera {index} unavailable ({devices.nDeviceNum} found)")
            info = ct.cast(devices.pDeviceInfo[index],
                           ct.POINTER(params.MV_CC_DEVICE_INFO)).contents
            self._cam = MvCamera()
            _call(self._cam.MV_CC_CreateHandle, info)
            setup.callback(_call, self._cam.MV_CC_DestroyHandle)
            _call(self._cam.MV_CC_OpenDevice, const.MV_ACCESS_Exclusive, 0)
            setup.callback(_call, self._cam.MV_CC_CloseDevice)
            _call(self._cam.MV_CC_SetEnumValueByString, "AcquisitionMode", "Continuous")
            _call(self._cam.MV_CC_SetEnumValueByString, "TriggerMode", "Off")
            self._open = True
            if exposure_us is not None:
                self.set_exposure_us(exposure_us)
            elif auto_exposure is not None:
                self.set_auto_exposure(auto_exposure)
            if gain is not None:
                self.set_gain(gain)
            elif auto_gain is not None:
                self.set_auto_gain(auto_gain)
            if software_trigger:
                set_enum = self._cam.MV_CC_SetEnumValueByString
                _call(set_enum, "TriggerMode", "On")
                setup.callback(_call, set_enum, "TriggerMode", "Off")
                _call(set_enum, "TriggerSource", "Software")
            _call(self._cam.MV_CC_StartGrabbing)
            setup.callback(_call, self._cam.MV_CC_StopGrabbing)
            self._resources = setup.pop_all()

    def isOpened(self):
        return self._open

    def _require_open(self):
        if not self._open:
            raise RuntimeError("Camera is closed")

    def _set_auto(self, node, enabled):
        mode = "Continuous" if enabled else "Off"
        _check(self._cam.MV_CC_SetEnumValueByString(node, mode), f"Set {node}")

    def set_auto_gain(self, enabled=True):
        with self._lock:
            self._require_open()
            self._set_auto("GainAuto", enabled)

    def set_auto_exposure(self, enabled=True):
        with self._lock:
            self._require_open()
            self._set_auto("ExposureAuto", enabled)

    def _set_manual(self, node, auto_node, value):
        with self._lock:
            self._require_open()
            value = float(value)
            self._set_auto(auto_node, False)
            _check(self._cam.MV_CC_SetFloatValue(node, value), f"Set {node}")

    def set_exposure_us(self, value):
        """Select manual exposure and set the time in microseconds."""
        self._set_manual("ExposureTime", "ExposureAuto", value)

    def set_gain(self, value):
        """Select manual gain and set the camera's Gain node."""
        self._set_manual("Gain", "GainAuto", value)

    def _get_float(self, node):
        with self._lock:
            self._require_open()
            result = params.MVCC_FLOATVALUE()
            _check(self._cam.MV_CC_GetFloatValue(node, result), f"Get {node}")
            return result.fCurValue

    def get_exposure_us(self):
        return self._get_float("ExposureTime")

    def get_gain(self):
        return self._get_float("Gain")

    def read(self, timeout_ms=1000):
        ok, image, _ = self._read(timeout_ms, include_info=False)
        return ok, image

    def read_with_info(self, timeout_ms=1000):
        """Return (ok, BGR image, FrameInfo), or (False, None, None)."""
        return self._read(timeout_ms, include_info=True)

    def _read(self, timeout_ms, include_info):
        if not isinstance(timeout_ms, int) or not 0 <= timeout_ms < 2**32:
            raise ValueError("timeout_ms must be an unsigned 32-bit integer")
        with self._lock:
            if not self._open:
                return False, None, None
            if self._software_trigger:
                _call(self._cam.MV_CC_SetCommandValue, "TriggerSoftware")
            frame = params.MV_FRAME_OUT()
            result = self._cam.MV_CC_GetImageBuffer(frame, timeout_ms)
            if (result & 0xffffffff) == (MV_E_NODATA & 0xffffffff):
                return False, None, None
            _check(result, "GetImageBuffer")
            try:
                info = None
                if include_info:
                    raw = frame.stFrameInfo
                    info = FrameInfo(raw.nFrameNum,
                                     (raw.nDevTimeStampHigh << 32) | raw.nDevTimeStampLow,
                                     raw.nWidth, raw.nHeight, raw.enPixelType)
                return True, _to_bgr(frame), info
            finally:
                _call(self._cam.MV_CC_FreeImageBuffer, frame)

    def release(self):
        with self._lock:
            self._open = False
            self._resources.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()


if __name__ == "__main__":
    try:
        with HikCapture(0, exposure_us=30_000, auto_gain=True) as cap:
            while cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    print("No frame received within 1 second.")
                    break
                cv2.imshow("Hikrobot", frame)
                if cv2.waitKey(1) & 0xff in (27, ord("q")):
                    break
    finally:
        cv2.destroyAllWindows()
