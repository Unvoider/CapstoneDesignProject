"""
실행 진입점.

    python -m pothole drive [--no-gps] [--source 0|영상경로] [--max-frames N]
    python -m pothole post  [--run data/runs/run_...] [--basemap osm|satellite]
    python -m pothole check
    python -m pothole iphone [--seconds 300] [--no-show]   아이폰 카메라 연결 시험
"""

import argparse
import logging
import sys
import time
from pathlib import Path

from . import config


def _setup_logging(log_file: Path | None = None):
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, mode="w", encoding="utf-8"))
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s - %(message)s",
                        handlers=handlers, force=True)


def _print_result(run_dir: Path):
    html = run_dir / "out" / "pothole_map.html"
    print(f"\n결과 지도: {html}" if html.exists() else f"\n지도 없음 (자세한 내용: {run_dir / 'out' / 'summary.json'})")


def cmd_drive(args, cfg):
    from . import drive, postprocess
    if args.source is not None:
        cfg["camera"]["source"] = args.source
    if args.no_show:
        cfg["drive"]["show"] = False
    run_dir = drive.run(cfg, use_gps=not args.no_gps, max_frames=args.max_frames)
    if cfg["drive"]["auto_postprocess"]:
        postprocess.process(run_dir, cfg)
        _print_result(run_dir)


def cmd_post(args, cfg):
    from . import postprocess
    if args.basemap:
        cfg["map"]["basemap"] = args.basemap
    run_dir = Path(args.run) if args.run else postprocess.latest_run()
    if run_dir is None:
        raise SystemExit("처리할 운행이 없습니다 (data/runs 가 비어 있음).")
    postprocess.process(run_dir, cfg)
    _print_result(run_dir)


def cmd_check(args, cfg):
    """GPS / 카메라 / 모델(GPU)을 차례로 점검하고 data/check_log.txt 에 남긴다."""
    log = logging.getLogger("check")
    ok_all = True

    log.info(f"Python {sys.version.split()[0]} ({sys.executable})")

    try:
        from . import gps
        for line in gps.check(cfg["gps"]["port"], cfg["gps"]["baud"]):
            log.info(line)
            ok_all &= "실패" not in line
    except Exception as e:
        log.error(f"GPS 점검 오류: {e}")
        ok_all = False

    frame = None
    try:
        from .camera import open_source
        src = open_source(cfg["camera"]["source"], cfg.get("iphone"))
        item = None
        for _ in range(10):
            item = src.read()
            if item:
                break
        src.release()
        if item:
            frame = item[0]
            log.info(f"카메라: 정상 - source={cfg['camera']['source']}, {frame.shape[1]}x{frame.shape[0]}")
        else:
            log.error("카메라: 실패 - 프레임을 읽지 못함")
            ok_all = False
    except Exception as e:
        log.error(f"카메라: 실패 - {e}")
        ok_all = False

    try:
        import numpy as np
        import torch
        from .drive import load_team_pipeline
        log.info(f"PyTorch {torch.__version__}, GPU: "
                 f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else '사용 불가(CPU로 실행)'}")
        pipeline = load_team_pipeline(cfg["model"])
        img = frame if frame is not None else np.zeros((480, 640, 3), dtype="uint8")
        pipeline.run_inference(frame=img, frame_id=0, timestamp=time.time())   # 워밍업
        times = [pipeline.run_inference(frame=img, frame_id=i, timestamp=time.time())["inference_ms"]
                 for i in range(1, 11)]
        log.info(f"모델: 정상 - 추론 평균 {sum(times) / len(times):.0f}ms (약 {1000 / (sum(times) / len(times)):.0f}fps)")
    except Exception as e:
        log.error(f"모델: 실패 - {e}")
        ok_all = False

    log.info("결과: " + ("전체 정상" if ok_all else "확인 필요 항목 있음"))


def cmd_iphone(args, cfg):
    """아이폰 연결 시험: 수신 프레임 수·초당 프레임 수·전송 지연을 data/iphone_test_log.txt 에 남긴다."""
    import json
    from . import iphone
    log = logging.getLogger("iphone")
    st = iphone.test(cfg["iphone"], args.seconds, show=not args.no_show)
    log.info("시험 결과: " + json.dumps(st, ensure_ascii=False))
    log.info(f"초당 수신 {st['receive_fps']}fps, 전송 지연 중앙값 {st['latency_ms_median']}ms "
             f"(95% {st['latency_ms_p95']}ms), 해상도 {st['frame_size'][0]}x{st['frame_size'][1]}")


def main():
    parser = argparse.ArgumentParser(prog="pothole")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("drive", help="운행 (종료 시 지도 자동 생성)")
    p.add_argument("--no-gps", action="store_true")
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--source", default=None, help="config.toml camera.source 대신 사용")
    p.add_argument("--max-frames", type=int, default=0, help="테스트용: N프레임 후 종료")

    p = sub.add_parser("post", help="지도 다시 만들기")
    p.add_argument("--run", default=None, help="운행 폴더 (기본: 가장 최근)")
    p.add_argument("--basemap", choices=["osm", "satellite"], default=None)

    sub.add_parser("check", help="GPS·카메라·모델 점검")

    p = sub.add_parser("iphone", help="아이폰 카메라 연결 시험")
    p.add_argument("--seconds", type=float, default=300)
    p.add_argument("--no-show", action="store_true")

    args = parser.parse_args()
    cfg = config.load()
    logs = {"check": "check_log.txt", "iphone": "iphone_test_log.txt"}
    _setup_logging(config.DATA_DIR / logs[args.cmd] if args.cmd in logs else None)
    {"drive": cmd_drive, "post": cmd_post, "check": cmd_check, "iphone": cmd_iphone}[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
