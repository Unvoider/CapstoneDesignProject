"""
지도 핀 사진: 포트홀 핀마다 대표 검출 순간의 화면에 바운딩박스를 그려 out/pins/ 에 저장한다.
지도에서 핀을 누르면 이 사진이 보인다.

사진 출처 (있는 것 순서대로)
  1. raw/drive.mp4 + raw/frames.csv  : 그 프레임을 꺼내 박스를 직접 그림 (save_video = true 일 때)
  2. raw/snapshots/frame_XXXXXX.jpg  : 운행 중 저장한 검출 캡처 중 가장 가까운 프레임
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import pandas as pd

logger = logging.getLogger("pins")
PIN_WIDTH = 480


def _draw(img, row, label: str):
    sx = img.shape[1] / float(row["image_width_px"]) if row.get("image_width_px") else 1.0
    sy = img.shape[0] / float(row["image_height_px"]) if row.get("image_height_px") else 1.0
    x1, y1 = int(row["bbox_x1_px"] * sx), int(row["bbox_y1_px"] * sy)
    x2, y2 = int(row["bbox_x2_px"] * sx), int(row["bbox_y2_px"] * sy)
    t = max(2, img.shape[1] // 400)
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), t)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
    ty = max(y1 - 6, th + 6)
    cv2.rectangle(img, (x1, ty - th - 6), (x1 + tw + 8, ty + 4), (0, 0, 255), -1)
    cv2.putText(img, label, (x1 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def _resize(img):
    if img.shape[1] > PIN_WIDTH:
        img = cv2.resize(img, (PIN_WIDTH, int(img.shape[0] * PIN_WIDTH / img.shape[1])), interpolation=cv2.INTER_AREA)
    return img


def make_pin_images(run_dir: Path, potholes: pd.DataFrame) -> dict:
    """{event_id: 'pins/파일.jpg'} (지도 html 기준 상대 경로)."""
    run_dir = Path(run_dir)
    raw, out = run_dir / "raw", run_dir / "out" / "pins"
    if potholes is None or potholes.empty:
        return {}
    out.mkdir(parents=True, exist_ok=True)

    vidx = {}
    cap = None
    if (raw / "drive.mp4").exists() and (raw / "frames.csv").exists():
        fr = pd.read_csv(raw / "frames.csv")
        vidx = dict(zip(fr["frame_id"].astype(int), fr["video_index"].astype(int)))
        cap = cv2.VideoCapture(str(raw / "drive.mp4"))
        if not cap.isOpened():
            cap = None
    snaps = {}
    if (raw / "snapshots").exists():
        for p in (raw / "snapshots").glob("frame_*.jpg"):
            try:
                snaps[int(p.stem.split("_")[1])] = p
            except (IndexError, ValueError):
                pass

    images = {}
    for no, (_, row) in enumerate(potholes.iterrows(), start=1):
        fid = int(row["frame_id"])
        label = f"No.{no}  {float(row['confidence']):.2f}"
        img = None
        if cap is not None and fid in vidx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, vidx[fid])
            ok, frame = cap.read()
            if ok:
                img = _draw(frame, row, label)
        if img is None and snaps:                 # 캡처에는 이미 박스가 그려져 있음
            near = min(snaps, key=lambda k: abs(k - fid))
            if abs(near - fid) <= 30:
                img = cv2.imread(str(snaps[near]))
                if img is not None:
                    cv2.putText(img, label + ("" if near == fid else f" (frame {near})"), (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
        if img is None:
            continue
        name = f"pin_{no:03d}.jpg"
        cv2.imwrite(str(out / name), _resize(img), [cv2.IMWRITE_JPEG_QUALITY, 85])
        images[str(row["event_id"])] = f"pins/{name}"
    if cap is not None:
        cap.release()
    logger.info("지도 핀 사진 %d/%d장", len(images), len(potholes))
    return images
