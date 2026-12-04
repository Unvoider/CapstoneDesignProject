"""
LC29H GPS: NMEA 파싱, 백그라운드 로거, 포트 탐색, 연결 점검.

로거는 RMC+GGA 한 쌍(같은 epoch)마다 gps.csv에 한 줄을 쓴다.
host_mono_ns 는 그 epoch의 첫 문장(RMC)을 받은 순간의 time.monotonic_ns()
(검출 프레임과 같은 시계). 모델 실행 중 읽기 지연은 후처리 C1에서 위성 시각으로 보정한다.
"""

import csv
import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import serial
from serial.tools import list_ports

from .schema import GpsRow, GPS_CSV_FIELDS

logger = logging.getLogger("gps")

KNOTS_TO_MPS = 0.514444
CP210X_VID_PID = (0x10C4, 0xEA60)   # LC29H HAT의 USB-시리얼 칩


# ----------------------------------------------------------------------
# NMEA 파싱
# ----------------------------------------------------------------------
def checksum_ok(line: str) -> bool:
    if not line.startswith("$") or "*" not in line:
        return False
    body, _, cs = line[1:].partition("*")
    calc = 0
    for ch in body:
        calc ^= ord(ch)
    try:
        return calc == int(cs[:2], 16)
    except ValueError:
        return False


def _dm_to_deg(value: str, hemi: str):
    if not value:
        return None
    dot = value.find(".")
    if dot < 0:
        dot = len(value)
    out = float(value[: dot - 2]) + float(value[dot - 2:]) / 60.0
    return -out if hemi in ("S", "W") else out


def _to_float(value: str, default=None):
    try:
        return float(value) if value != "" else default
    except ValueError:
        return default


def _gps_utc(hhmmss: str, ddmmyy: str) -> str:
    if not hhmmss or not ddmmyy or len(ddmmyy) != 6:
        return ""
    try:
        s = float(hhmmss[4:])
        sec = int(s)
        dt = datetime(2000 + int(ddmmyy[4:6]), int(ddmmyy[2:4]), int(ddmmyy[0:2]),
                      int(hhmmss[0:2]), int(hhmmss[2:4]), sec,
                      int(round((s - sec) * 1000)) * 1000, tzinfo=timezone.utc)
        return dt.isoformat(timespec="milliseconds")
    except ValueError:
        return ""


class EpochAssembler:
    """RMC + GGA(같은 UTC 시각) → GpsRow dict."""

    def __init__(self):
        self._rmc = None
        self._heading = 0.0
        self.count = 0

    def feed(self, line: str, mono_ns: int):
        if not checksum_ok(line):
            return None
        f = line.split("*")[0].split(",")
        kind = f[0][3:]
        if kind == "RMC":
            self._rmc = (f[1], f, mono_ns, datetime.now(timezone.utc).isoformat(timespec="milliseconds"))
            return None
        if kind != "GGA" or self._rmc is None or self._rmc[0] != f[1]:
            return None

        _, rmc, mono, host_utc = self._rmc
        self._rmc = None
        fix_quality = int(f[6]) if f[6].isdigit() else 0
        lat = _dm_to_deg(f[2], f[3]) if len(f) > 5 else None
        lon = _dm_to_deg(f[4], f[5]) if len(f) > 5 else None
        course = _to_float(rmc[8]) if len(rmc) > 8 else None
        if course is not None:
            self._heading = course

        row = GpsRow(
            sample_id=f"gps_{self.count:06d}",
            host_utc=host_utc,
            host_mono_ns=mono,
            latitude_deg=lat if lat is not None else float("nan"),
            longitude_deg=lon if lon is not None else float("nan"),
            fix_valid=(len(rmc) > 2 and rmc[2] == "A" and fix_quality >= 1),
            satellites_used=int(f[7]) if f[7].isdigit() else 0,
            hdop=_to_float(f[8], float("nan")),
            speed_mps=round((_to_float(rmc[7], 0.0) or 0.0) * KNOTS_TO_MPS, 3) if len(rmc) > 7 else 0.0,
            heading_deg=self._heading,
        ).to_dict()
        row["gps_utc"] = _gps_utc(rmc[1], rmc[9] if len(rmc) > 9 else "")
        row["fix_quality"] = fix_quality
        self.count += 1
        return row


# ----------------------------------------------------------------------
# 포트 탐색
# ----------------------------------------------------------------------
def find_port(port_setting: str = "auto"):
    if port_setting and port_setting != "auto":
        return port_setting
    for p in list_ports.comports():
        if (p.vid, p.pid) == CP210X_VID_PID:
            return p.device
    return None


# ----------------------------------------------------------------------
# 백그라운드 로거 (자동 재연결)
# ----------------------------------------------------------------------
class GpsLogger:
    def __init__(self, port_setting: str, baud: int, out_csv: Path):
        self.port_setting = port_setting
        self.baud = baud
        self.out_csv = Path(out_csv)
        self._stop = threading.Event()
        self._thread = None
        self._lock = threading.Lock()
        self.samples = 0
        self.valid = 0
        self.last = None
        self.error = None
        self.reconnects = 0
        self.last_rx_mono = None

    def start(self):
        self._thread = threading.Thread(target=self._run, name="GpsLogger", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout)

    def status(self) -> dict:
        with self._lock:
            last = dict(self.last) if self.last else None
        stale = self.last_rx_mono is not None and (time.monotonic() - self.last_rx_mono) > 3.0
        return {"samples": self.samples, "valid": self.valid, "last": last,
                "error": self.error, "stale": stale, "reconnects": self.reconnects}

    def _run(self):
        self.out_csv.parent.mkdir(parents=True, exist_ok=True)
        new_file = not self.out_csv.exists() or self.out_csv.stat().st_size == 0
        asm = EpochAssembler()
        with self.out_csv.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=GPS_CSV_FIELDS)
            if new_file:
                writer.writeheader()
            while not self._stop.is_set():
                port = find_port(self.port_setting)
                if port is None:
                    self.error = "GPS 포트를 찾지 못함 (USB 연결 확인)"
                    time.sleep(1.0)
                    continue
                try:
                    with serial.Serial(port, self.baud, timeout=1) as ser:
                        logger.info(f"GPS 연결: {port} @ {self.baud}")
                        self.error = None
                        while not self._stop.is_set():
                            raw = ser.readline()
                            if not raw:
                                continue
                            mono = time.monotonic_ns()
                            self.last_rx_mono = time.monotonic()
                            row = asm.feed(raw.decode("ascii", errors="ignore").strip(), mono)
                            if row is None:
                                continue
                            writer.writerow(row)
                            f.flush()
                            with self._lock:
                                self.last = row
                            self.samples += 1
                            self.valid += int(row["fix_valid"])
                except (serial.SerialException, OSError) as e:
                    # 주행 중 USB가 잠깐 빠져도 기록을 멈추지 않고 다시 연결
                    self.error = f"GPS 연결 끊김, 재연결 시도 중 ({e})"
                    logger.warning(self.error)
                    self.reconnects += 1
                    time.sleep(1.0)
        logger.info(f"GPS 기록 종료: {self.samples}개 (유효 {self.valid}개, 재연결 {self.reconnects}회)")


# ----------------------------------------------------------------------
# 연결 점검 (check 명령)
# ----------------------------------------------------------------------
def check(port_setting: str, baud: int, seconds: float = 5.0) -> list[str]:
    lines = []
    ports = list(list_ports.comports())
    lines.append("COM 포트: " + (", ".join(f"{p.device}({p.description})" for p in ports) or "없음"))
    port = find_port(port_setting)
    if port is None:
        lines.append("GPS: 실패 - CP210x(LC29H) 포트 없음. USB 연결/드라이버/점퍼(A) 확인")
        return lines
    asm = EpochAssembler()
    nmea = 0
    last = None
    try:
        with serial.Serial(port, baud, timeout=1) as ser:
            end = time.time() + seconds
            while time.time() < end:
                raw = ser.readline()
                if raw.startswith(b"$"):
                    nmea += 1
                row = asm.feed(raw.decode("ascii", errors="ignore").strip(), time.monotonic_ns())
                if row:
                    last = row
    except serial.SerialException as e:
        lines.append(f"GPS: 실패 - {port} 열기 오류 ({e}). 다른 프로그램이 사용 중인지 확인")
        return lines
    if nmea == 0:
        lines.append(f"GPS: 실패 - {port} 에서 데이터 없음. 보드 점퍼가 A(USB)인지 확인")
    elif last is None or not last["fix_valid"]:
        sats = last["satellites_used"] if last else 0
        lines.append(f"GPS: 연결 정상, 위치 미수신 (NMEA {nmea}줄, 위성 {sats}개) - 안테나/하늘 확인")
    else:
        lines.append(f"GPS: 정상 - {port}, 위성 {last['satellites_used']}개, HDOP {last['hdop']}, "
                     f"위치 {last['latitude_deg']:.6f}, {last['longitude_deg']:.6f}")
    return lines
