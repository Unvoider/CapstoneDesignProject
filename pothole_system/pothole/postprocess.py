"""
운행 후처리: raw/ (운행 중 기록) → out/ (결과). raw/는 읽기만 하므로 설정을 바꿔 몇 번이든 다시 만들 수 있다.

  1. 검출 정규화        raw/detections.jsonl → out/detections.csv
  2. C1 GPS 시각 재계산  ┐
  3. C2 GPS 품질 필터    ┘ raw/gps.csv → out/gps_corrected.csv
  4. C3 시간 보간 매칭    → out/pothole_events.csv   (검출별, 채택/제외 사유 포함)
  4b. C5 카메라 앞쪽 거리 → config [c5] enabled = true 일 때 포트홀 위치를 앞으로 옮김
  5. C4 신뢰도 가중 병합  → out/potholes.csv         (지도에 찍히는 포트홀)
  6. 지도               → out/pothole_map.html (확대·레이어 전환, 핀을 누르면 검출 사진), out/pothole_map.png (공유용 그림)
                          핀 사진 → out/pins/
  요약                  → out/summary.json        (적용 보정 버전·설정·결과)
"""

import json
import logging
import shutil
from pathlib import Path

import pandas as pd

from . import accuracy, config
from .mapping import make_map
from .schema import DetectionRow

logger = logging.getLogger("post")


def load_detections(jsonl_path: Path, min_conf: float) -> pd.DataFrame:
    rows, n = [], 0
    if jsonl_path.exists():
        with jsonl_path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    frame = json.loads(line)
                except json.JSONDecodeError:
                    continue            # 강제 종료로 잘린 마지막 줄
                for det in frame.get("detections", []):
                    if float(det["confidence"]) < min_conf or len(det["bbox"]) != 4:
                        continue
                    n += 1
                    x1, y1, x2, y2 = map(float, det["bbox"])
                    rows.append(DetectionRow(
                        event_id=f"det_{n:06d}", frame_id=int(frame["frame_id"]),
                        frame_captured_utc=frame["frame_captured_utc"],
                        frame_captured_mono_ns=int(frame["frame_captured_mono_ns"]),
                        class_name=det.get("class_name", "pothole"), confidence=float(det["confidence"]),
                        bbox_x1_px=x1, bbox_y1_px=y1, bbox_x2_px=x2, bbox_y2_px=y2,
                        image_width_px=frame.get("image_width_px"), image_height_px=frame.get("image_height_px"),
                    ).to_dict())
    return pd.DataFrame(rows)


def process(run_dir: Path, cfg: dict) -> dict:
    run_dir = Path(run_dir)
    raw, out = run_dir / "raw", run_dir / "out"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    a = cfg["accuracy"]
    summary = {"run": run_dir.name, "corrections_version": accuracy.CORRECTIONS_VERSION,
               "accuracy_config": a,
               "c5_config": cfg.get("c5", {}), "results": {}}
    res = summary["results"]

    detections = load_detections(raw / "detections.jsonl", cfg["model"]["conf"])
    detections.to_csv(out / "detections.csv", index=False)
    summary["detections"] = len(detections)

    gps_csv = raw / "gps.csv"
    if not gps_csv.exists():
        summary["result"] = "GPS 기록 없음 (--no-gps 운행): 지도 생략"
        return _finish(out, summary)

    gps = pd.read_csv(gps_csv)
    summary["gps_samples"] = len(gps)
    gps, res["C1_rebase_gps_time"] = accuracy.rebase_gps_time(gps, window_s=a["rebase_window_s"])
    gps, res["C2_quality_filter"] = accuracy.filter_gps_quality(gps, a)
    gps.to_csv(out / "gps_corrected.csv", index=False)

    off_ns = int(float(a.get("frame_time_offset_ms", 0.0)) * 1e6)
    if off_ns and len(detections):                       # C6 프레임 시각 보정
        detections = detections.copy()
        detections["frame_captured_mono_ns"] = detections["frame_captured_mono_ns"] - off_ns
    events = (accuracy.match_interpolated(gps, detections, a) if len(detections)
              else pd.DataFrame(columns=accuracy.OUTPUT_COLUMNS))
    c5 = cfg.get("c5", {})
    if c5.get("enabled") and len(events):
        events, res["C5_forward_offset"] = accuracy.apply_forward_offset(events, gps, c5)
    else:
        res["C5_forward_offset"] = {"applied": False, "reason": "config [c5] enabled = false"}
    events.to_csv(out / "pothole_events.csv", index=False)
    res["C3_interpolated_match"] = events["match_status"].value_counts().to_dict() if len(events) else {}

    potholes = accuracy.merge_weighted(events, merge_m=a["merge_m"], track_gap_ms=a["track_gap_ms"])
    potholes.to_csv(out / "potholes.csv", index=False)
    summary["potholes"] = len(potholes)

    route = gps[gps["quality_ok"]]
    if route.empty:
        summary["result"] = "품질 기준을 통과한 GPS 위치가 없어 지도 생략"
        return _finish(out, summary)
    route.to_csv(out / "gps_route.csv", index=False)
    try:                                  # 핀 사진 (실패해도 지도는 만든다)
        from .pins import make_pin_images
        images = make_pin_images(run_dir, potholes)
    except Exception as e:
        images = {}
        logger.warning("핀 사진 생성 실패: %s", e)
    summary["pin_images"] = len(images)
    make_map(str(out / "gps_route.csv"), str(out / "potholes.csv"), str(out / "pothole_map.html"),
             basemap=cfg["map"]["basemap"], images=images)
    summary["map"] = str(out / "pothole_map.html")
    try:
        from .mapimage import make_image
        summary["map_image"] = make_image(str(out / "gps_route.csv"), str(out / "potholes.csv"),
                                          str(out / "pothole_map.png"))
    except Exception as e:          # 그림 실패가 지도·결과 파일 생성을 막지 않게
        logger.warning(f"지도 이미지 생성 실패: {e}")
        summary["map_image"] = f"실패: {e}"
    summary["result"] = "ok"
    return _finish(out, summary)


def _finish(out: Path, summary: dict) -> dict:
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"후처리 {summary['run']}: {summary.get('result')} | 검출 {summary.get('detections', 0)}, "
                f"지도 포트홀 {summary.get('potholes', 0)}")
    return summary


def latest_run():
    # run_YYYYmmdd_HHMMSS 만 대상 (run_sample_route 같은 시험용 폴더 제외)
    runs = sorted(p for p in (config.DATA_DIR / "runs").glob("run_[0-9]*") if (p / "raw").is_dir())
    return runs[-1] if runs else None
