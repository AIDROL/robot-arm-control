"""Best-effort live camera previews shared with separate local viewers."""

from contextlib import contextmanager
import json
from os import environ
from pathlib import Path
import subprocess
from sys import executable, stderr
from threading import Event, Thread
from time import monotonic, time

import cv2
import numpy as np


@contextmanager
def publish(directory, camera_name, source, *, rgb=False, interval=.125):
    """Sample a frame source in a worker and replace its latest JPEG atomically."""
    stop = Event()
    path = directory / f"{camera_name}.jpg"
    temporary = path.with_suffix(".tmp")

    def update():
        frames_published = 0
        failure = None
        try:
            directory.mkdir(parents=True, exist_ok=True)
            with source as read:
                while not stop.is_set():
                    started = monotonic()
                    image = read()
                    if image is not None:
                        if image.shape[1] > 960:
                            scale = 960 / image.shape[1]
                            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                        if rgb:
                            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
                        ok, payload = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 78])
                        if ok:
                            temporary.write_bytes(payload.tobytes())
                            temporary.replace(path)
                            frames_published += 1
                    stop.wait(max(0., interval - (monotonic() - started)))
        except Exception as error:
            failure = str(error)
            print(f"{camera_name} 预览停止。{error}", file=stderr, flush=True)
        finally:
            for file in (path, temporary):
                try:
                    file.unlink(missing_ok=True)
                except OSError as error:
                    print(f"{camera_name} 预览清理失败。{error}", file=stderr, flush=True)
            try:
                report = {"frames_published": frames_published, "error": failure}
                path.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False) + "\n", encoding="utf-8")
            except OSError as error:
                print(f"{camera_name} 预览记录保存失败。{error}", file=stderr, flush=True)

    worker = Thread(target=update, name=f"{camera_name}-preview", daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join(timeout=1.)


@contextmanager
def isolated_hik_preview(directory, camera_index, exposure_us):
    """Keep vendor USB threads outside the arm process. EOF releases the camera."""
    child = subprocess.Popen(
        [executable, "-B", "-m", "arm.preview", str(directory), str(camera_index), str(exposure_us)],
        cwd=Path(__file__).resolve().parents[1], stdin=subprocess.PIPE, start_new_session=True)
    try:
        yield
    finally:
        child.stdin.close()
        try:
            code = child.wait(timeout=3.)
        except subprocess.TimeoutExpired:
            child.kill()
            code = child.wait()
        if code:
            print(f"海康预览进程已退出，退出码 {code}。", file=stderr, flush=True)


def latest_preview(logs, camera_name):
    """Return the latest run's frame path while it is fresh."""
    current = max(logs.glob("*-run"), default=None)
    if current is None:
        return None
    path = current / "preview" / f"{camera_name}.jpg"
    try:
        if time() - path.stat().st_mtime < 1.5:
            return path
    except FileNotFoundError:
        pass
    return None


def view(logs, camera_name):
    if not environ.get("DISPLAY"):
        raise RuntimeError("请在 Ubuntu 桌面终端运行相机查看命令，当前没有 X11 显示")
    ui_framework = getattr(cv2, "currentUIFramework", None)
    if ui_framework is not None and not ui_framework():
        raise RuntimeError("当前 OpenCV 环境缺少窗口显示支持")

    title = "Overhead Hikrobot" if camera_name == "hik" else "Wrist D435 RGB"
    waiting = np.zeros((320, 620, 3), dtype=np.uint8)
    cv2.putText(waiting, "Waiting for run --preview  |  Q / Esc to close", (24, 165),
                cv2.FONT_HERSHEY_SIMPLEX, .65, (235, 235, 235), 1, cv2.LINE_AA)

    cv2.namedWindow(title, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(title, 800, 600)
    try:
        while True:
            path = latest_preview(logs, camera_name)
            frame = None
            if path is not None:
                try:
                    encoded = np.frombuffer(path.read_bytes(), dtype=np.uint8)
                    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                except FileNotFoundError:
                    pass
            cv2.imshow(title, frame if frame is not None else waiting)
            key = cv2.waitKey(100) & 0xff
            try:
                visible = cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE)
            except cv2.error:
                visible = 0
            if key in (ord("q"), 27) or visible < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        try:
            cv2.destroyWindow(title)
        except cv2.error:
            pass
    return 0


if __name__ == "__main__":
    from sys import argv, stdin
    from overhead_locator import hik_preview_source

    folder, index, exposure = argv[1:]
    with publish(Path(folder), "hik", hik_preview_source(int(index), float(exposure)), interval=.2):
        stdin.buffer.read(1)
