"""
실시간 운행: 카메라 → 팀 원본 파이프라인(추론) → 검출 기록, GPS는 별도 스레드로 기록.

운행 폴더 data/runs/run_YYYYmmdd_HHMMSS/raw/
    gps.csv           GPS 샘플
    detections.jsonl  포트홀이 검출된 프레임 (한 줄 = 한 프레임)
    snapshots/        검출 순간 캡처
    meta.json         설정·통계
    run.log
    drive.mp4         (save_video = true 일 때)
"""

import json
import logging
import os
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2

from . import config
from .camera import open_source
from .gps import GpsLogger, find_port

logger = logging.getLogger("drive")


def load_team_pipeline(model_cfg: dict):
    """
    팀 원본(pothole_pipeline.py, 위치는 config의 model.pipeline_dir)을 수정 없이 불러온다.
    원본은 불러오는 순간 현재 폴더에 logs/ 를 만들기 때문에, 임시 폴더에서 불러온다.
    """
    sys.path.insert(0, model_cfg.get("pipeline_dir", str(config.TEAM_DIR)))
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            import pothole_pipeline as team
            pipeline = team.PotholeDetectorPipeline(
                model_path=model_cfg["path"], conf_threshold=model_cfg["conf"], imgsz=model_cfg["imgsz"],
            )
        finally:
            os.chdir(cwd)
    return pipeline


def new_run_dir() -> Path:
    run_dir = config.DATA_DIR / "runs" / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    (run_dir / "raw" / "snapshots").mkdir(parents=True)
    return run_dir


def _frame_record(payload: dict, mono_ns: int, wall: float, w: int, h: int) -> dict:
    """원본 파이프라인 출력 → 후처리 입력 형식."""
    return {
        "frame_id": payload["frame_id"],
        "frame_captured_utc": datetime.fromtimestamp(wall, tz=timezone.utc).isoformat(timespec="milliseconds"),
        "frame_captured_mono_ns": mono_ns,
        "image_width_px": w,
        "image_height_px": h,
        "inference_ms": payload["inference_ms"],
        "detections": [
            {"class_name": "pothole", "confidence": d["confidence"],
             "bbox": [d["bbox"]["x1"], d["bbox"]["y1"], d["bbox"]["x2"], d["bbox"]["y2"]]}
            for d in payload["potholes"]
        ],
    }


def _draw_status(frame, payload, gps_status, no_frame_warning=False):
    cv2.putText(frame, f"Frame {payload['frame_id']} | Potholes {payload['total_count']} | "
                       f"{payload['inference_ms']:.0f}ms",
                (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    if gps_status is None:
        text, color = "GPS: off", (160, 160, 160)
    elif gps_status["error"] or gps_status["stale"]:
        text, color = "GPS: LOST - check USB", (0, 0, 255)
    elif gps_status["last"] is None:
        text, color = "GPS: waiting...", (0, 165, 255)
    elif gps_status["last"]["fix_valid"]:
        last = gps_status["last"]
        text = f"GPS: FIX sats={last['satellites_used']} {last['speed_mps'] * 3.6:.0f}km/h"
        color = (0, 255, 0)
    else:
        text, color = f"GPS: no fix (sats={gps_status['last']['satellites_used']})", (0, 165, 255)
    cv2.putText(frame, text, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return frame


def run(cfg: dict, use_gps: bool = True, max_frames: int = 0) -> Path:
    run_dir = new_run_dir()
    raw = run_dir / "raw"
    fh = logging.FileHandler(raw / "run.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s - %(message)s"))
    logging.getLogger().addHandler(fh)
    logger.info(f"운행 폴더: {run_dir}")

    dcfg, gcfg = cfg["drive"], cfg["gps"]

    # GPS
    gps = None
    if use_gps:
        if find_port(gcfg["port"]) is None:
            raise SystemExit("GPS 포트를 찾지 못했습니다. USB 연결을 확인하거나 --no-gps 로 실행하세요.")
        gps = GpsLogger(gcfg["port"], gcfg["baud"], raw / "gps.csv")
        gps.start()
        deadline = time.time() + gcfg["wait_fix_s"]
        logger.info(f"GPS 위치 수신 대기 (최대 {gcfg['wait_fix_s']}초)")
        while time.time() < deadline:
            st = gps.status()
            if st["last"] and st["last"]["fix_valid"]:
                logger.info("GPS 위치 수신 완료")
                break
            time.sleep(1)
        else:
            logger.warning("GPS 위치 미수신 상태로 시작 (위치 없는 검출은 지도에서 제외)")

    pipeline = load_team_pipeline(cfg["model"])
    src = open_source(cfg["camera"]["source"], cfg.get("iphone"))

    writer = None
    if dcfg["save_video"]:
        writer = cv2.VideoWriter(str(raw / "drive.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 src.fps, (src.width, src.height))

    meta = {
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": cfg, "use_gps": use_gps, "frame_size": [src.width, src.height],
    }
    frame_id, detected, last_snap, infer_ms = 0, 0, 0.0, 0.0
    t0 = time.perf_counter()
    logger.info("검출 시작 (종료: 화면에서 q / 콘솔에서 Ctrl+C)")

    try:
        with (raw / "detections.jsonl").open("a", encoding="utf-8") as det_file:
            while True:
                item = src.read()
                if item is None:
                    logger.info("영상 입력 종료")
                    break
                frame, mono_ns, wall = item

                payload = pipeline.run_inference(frame=frame, frame_id=frame_id, timestamp=wall)
                infer_ms += payload["inference_ms"]

                if payload["total_count"] > 0:
                    det_file.write(json.dumps(_frame_record(payload, mono_ns, wall, src.width, src.height),
                                              ensure_ascii=False) + "\n")
                    det_file.flush()
                    detected += 1

                vis = pipeline.draw_bounding_boxes(frame, payload)
                _draw_status(vis, payload, gps.status() if gps else None)

                if payload["total_count"] > 0 and wall - last_snap >= dcfg["snapshot_interval_s"]:
                    cv2.imwrite(str(raw / "snapshots" / f"frame_{frame_id:06d}.jpg"), vis)
                    last_snap = wall
                if writer is not None:
                    writer.write(vis)
                if dcfg["show"]:
                    cv2.imshow("Pothole Drive", vis)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                frame_id += 1
                if max_frames and frame_id >= max_frames:
                    logger.info(f"max_frames {max_frames} 도달")
                    break
    except KeyboardInterrupt:
        logger.info("사용자 종료")
    finally:
        src.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        if gps:
            gps.stop()
        n = max(frame_id, 1)
        st = gps.status() if gps else None
        meta.update({
            "ended_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "frames": frame_id, "detected_frames": detected,
            "avg_fps": round(frame_id / max(time.perf_counter() - t0, 1e-6), 2),
            "avg_inference_ms": round(infer_ms / n, 1),
            "gps_samples": st["samples"] if st else 0,
            "gps_valid_samples": st["valid"] if st else 0,
            "gps_reconnects": st["reconnects"] if st else 0,
        })
        if hasattr(src, "stats"):
            meta["camera_stats"] = src.stats()
            logger.info(f"아이폰 입력: {meta['camera_stats']}")
        (raw / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info(f"운행 종료: 프레임 {frame_id}, 검출 프레임 {detected}, 평균 {meta['avg_fps']}fps, "
                    f"GPS {meta['gps_samples']}개(유효 {meta['gps_valid_samples']}, 재연결 {meta['gps_reconnects']})")
        logging.getLogger().removeHandler(fh)
        fh.close()

    return run_dir
