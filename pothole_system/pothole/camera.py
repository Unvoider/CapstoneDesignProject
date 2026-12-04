"""
카메라 입력 소스. drive.py는 소스 종류와 상관없이 같은 방식으로 프레임을 받는다.

    src = open_source(cfg["camera"]["source"])
    item = src.read()        # None 이면 입력 종료
    frame, mono_ns, wall = item
    src.release()

mono_ns : 프레임 촬영(수신) 시각, time.monotonic_ns() 기준 (GPS 기록과 같은 시계)
wall    : time.time() (UTC 표시용)
"""

import time

import cv2


class CvSource:
    """웹캠 번호 또는 영상 파일."""

    def __init__(self, spec: str):
        self.spec = int(spec) if str(spec).isdigit() else spec
        self.cap = cv2.VideoCapture(self.spec)
        if not self.cap.isOpened():
            raise RuntimeError(f"카메라 또는 영상을 열 수 없습니다: {spec}")
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            return None
        return frame, time.monotonic_ns(), time.time()

    def release(self):
        self.cap.release()


def open_source(spec, iphone_cfg: dict | None = None):
    spec = str(spec)
    if spec.lower() == "iphone":
        from .iphone import IphoneSource
        return IphoneSource(iphone_cfg or {"port": 8443, "setup_port": 8080, "width": 1280,
                                            "height": 720, "jpeg_quality": 0.8})
    return CvSource(spec)
