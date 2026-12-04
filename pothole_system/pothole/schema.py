"""운행 기록 데이터 형식."""

from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class DetectionRow:
    event_id: str
    frame_id: int
    frame_captured_utc: str
    frame_captured_mono_ns: int
    class_name: str
    confidence: float
    bbox_x1_px: float
    bbox_y1_px: float
    bbox_x2_px: float
    bbox_y2_px: float
    image_width_px: int | None
    image_height_px: int | None
    source_type: str = "json_detection"

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class GpsRow:
    sample_id: str
    host_utc: str
    host_mono_ns: int
    latitude_deg: float
    longitude_deg: float
    fix_valid: bool
    satellites_used: int
    hdop: float
    speed_mps: float
    heading_deg: float
    source_type: str = "lc29h"

    def to_dict(self):
        return asdict(self)


GPS_CSV_FIELDS = list(GpsRow.__dataclass_fields__.keys()) + ["gps_utc", "fix_quality"]
