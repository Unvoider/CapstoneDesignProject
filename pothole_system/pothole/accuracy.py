"""
위치 정확도 보정 (실측 전 적용분).

적용 순서 (postprocess.py에서 호출)
  C1. GPS 시각 재계산   rebase_gps_time()
  C2. GPS 품질 필터      filter_gps_quality()
  C3. 시간 보간 매칭     match_interpolated()
  C4. 신뢰도 가중 병합   merge_weighted()

설정값은 config.toml [accuracy], 적용 내역은 운행 폴더 out/summary.json 에 기록된다.

실측 후 적용 예정: C5 카메라 앞쪽 거리 보정, C6 아이폰 프레임 시각 보정,
C7 GPS 5~10Hz, C8 GPS 절대 오차 확인, C2·C4 기준값 조정
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

CORRECTIONS_VERSION = "pre-field-1"   # 설정값은 config.toml [accuracy]

EARTH_R = 6_371_000.0


def haversine_m(lat1, lon1, lat2, lon2):
    dlat, dlon = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_R * math.asin(math.sqrt(a))


# ----------------------------------------------------------------------
# C1. GPS 시각 재계산
# ----------------------------------------------------------------------
def rebase_gps_time(gps: pd.DataFrame, window_s: float = 60.0) -> tuple[pd.DataFrame, dict]:
    """
    문제: 모델 추론 중에는 GPS 문장을 늦게 읽어 host_mono_ns가 최대 ~1초 밀린다.
    해결: 각 샘플의 위성 시각(gps_utc)은 정확하므로,
          host_mono_ns - gps_time 의 '하한선'(가장 빨리 읽힌 샘플들)을 PC↔GPS 시계 차로 보고
          host_mono_ns_corr = gps_time + 하한선 으로 다시 계산한다.
          하한선은 window_s 구간 최솟값을 써서 PC 시계의 느린 드리프트도 따라간다.
    원본 host_mono_ns는 host_mono_ns_raw 열로 보존한다.
    """
    gps = gps.copy()
    gps["host_mono_ns_raw"] = gps["host_mono_ns"]
    info = {"applied": False, "rows_rebased": 0}

    if "gps_utc" not in gps.columns:
        info["reason"] = "gps_utc 열 없음 (구버전 로그)"
        return gps, info

    gps_t = pd.to_datetime(gps["gps_utc"], utc=True, errors="coerce")
    ok = gps_t.notna()
    if ok.sum() < 3:
        info["reason"] = "gps_utc 유효 샘플 부족"
        return gps, info

    # pandas 버전마다 datetime 내부 단위(ns/us/ms)가 달라서 int64 변환 대신 초 단위로 직접 계산
    gps_s = (gps_t[ok] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy()
    mono_s = (gps.loc[ok, "host_mono_ns"].astype("int64") / 1e9).to_numpy()
    diff = mono_s - gps_s

    # 구간 최솟값(하한선): 각 샘플 기준 ±window/2 안의 최솟값
    half = window_s / 2.0
    order = np.argsort(gps_s)
    gs, df_ = gps_s[order], diff[order]
    lower = np.empty_like(df_)
    j0 = 0
    j1 = 0
    n = len(gs)
    for i in range(n):
        while gs[j0] < gs[i] - half:
            j0 += 1
        while j1 < n and gs[j1] <= gs[i] + half:
            j1 += 1
        lower[i] = df_[j0:j1].min()
    offset = np.empty_like(lower)
    offset[order] = lower

    corr_ns = np.round((gps_s + offset) * 1e9).astype("int64")
    gps.loc[ok, "host_mono_ns"] = corr_ns
    delay_ms = (diff - offset) * 1000.0

    info.update({
        "applied": True,
        "rows_rebased": int(ok.sum()),
        "read_delay_ms_median": round(float(np.median(delay_ms)), 1),
        "read_delay_ms_p95": round(float(np.percentile(delay_ms, 95)), 1),
        "read_delay_ms_max": round(float(delay_ms.max()), 1),
    })
    return gps, info


# ----------------------------------------------------------------------
# C2. 품질 필터
# ----------------------------------------------------------------------
def filter_gps_quality(gps: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """fix 상태 / 위성 수 / HDOP / 비정상 점프 기준으로 quality_ok, quality_reason 열을 붙인다."""
    gps = gps.sort_values("host_mono_ns").reset_index(drop=True).copy()
    reason = pd.Series("", index=gps.index, dtype="object")

    fix_valid = gps["fix_valid"].astype(str).str.lower().isin(["true", "1"])
    reason[~fix_valid] = "no_fix"
    reason[(reason == "") & gps[["latitude_deg", "longitude_deg"]].isna().any(axis=1)] = "no_position"
    if "fix_quality" in gps.columns:
        reason[(reason == "") & (gps["fix_quality"].fillna(0) < cfg["min_fix_quality"])] = "fix_quality"
    reason[(reason == "") & (gps["satellites_used"].fillna(0) < cfg["min_satellites"])] = "few_satellites"
    reason[(reason == "") & (gps["hdop"].fillna(99) > cfg["max_hdop"])] = "high_hdop"

    # 점프 필터: 직전 '정상' 샘플 대비 이동거리가 물리적으로 불가능하면 제거
    prev = None
    for i in gps.index:
        if reason[i]:
            continue
        lat, lon, t = gps.at[i, "latitude_deg"], gps.at[i, "longitude_deg"], gps.at[i, "host_mono_ns"]
        if prev is not None:
            dt = max((t - prev[2]) / 1e9, 1e-3)
            dist = haversine_m(prev[0], prev[1], lat, lon)
            v_rep = max(float(gps.at[i, "speed_mps"] or 0), float(prev[3] or 0))
            if dist / dt > cfg["max_speed_mps"] or dist > v_rep * dt * 1.5 + cfg["jump_margin_m"]:
                reason[i] = "position_jump"
                continue
        prev = (lat, lon, t, gps.at[i, "speed_mps"])

    gps["quality_ok"] = reason == ""
    gps["quality_reason"] = reason
    counts = reason[reason != ""].value_counts().to_dict()
    return gps, {"kept": int(gps["quality_ok"].sum()), "dropped": int((~gps["quality_ok"]).sum()), "dropped_by_reason": counts}


# ----------------------------------------------------------------------
# C3. 시간 보간 매칭
# ----------------------------------------------------------------------
OUTPUT_COLUMNS = [
    "event_id", "frame_id", "frame_captured_utc", "frame_captured_mono_ns", "class_name",
    "confidence", "bbox_x1_px", "bbox_y1_px", "bbox_x2_px", "bbox_y2_px",
    "image_width_px", "image_height_px", "vehicle_latitude_deg", "vehicle_longitude_deg",
    "pothole_latitude_deg", "pothole_longitude_deg", "time_delta_ms", "match_status",
    "position_method", "source_type_detection", "source_type_position", "gps_gap_ms",
]


def match_interpolated(gps: pd.DataFrame, detections: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    검출 시각 t를 감싸는 앞뒤 '정상' GPS 샘플 사이를 시간 비율로 선형 보간한다.
    - 앞뒤 간격 <= max_gap_ms : position_method = "interpolated"
    - 아니면 가장 가까운 샘플이 nearest_fallback_ms 이내 : "nearest"
    - 둘 다 아니면 rejected_no_gps (fix가 없던 구간이면 rejected_invalid_fix)
    match_events.py와 같은 출력 열 + gps_gap_ms.
    """
    good = gps[gps["quality_ok"]].sort_values("host_mono_ns")
    t_good = good["host_mono_ns"].to_numpy(dtype="int64")
    lat_good = good["latitude_deg"].to_numpy(dtype=float)
    lon_good = good["longitude_deg"].to_numpy(dtype=float)
    src_good = good["source_type"].to_numpy() if "source_type" in good else np.array(["gps"] * len(good))

    t_all = gps.sort_values("host_mono_ns")["host_mono_ns"].to_numpy(dtype="int64")
    max_gap = cfg["max_gap_ms"] * 1e6
    near_tol = cfg["nearest_fallback_ms"] * 1e6

    rows = []
    for _, d in detections.iterrows():
        t = int(d["frame_captured_mono_ns"])
        out = d.to_dict()
        out.update({
            "vehicle_latitude_deg": np.nan, "vehicle_longitude_deg": np.nan,
            "pothole_latitude_deg": np.nan, "pothole_longitude_deg": np.nan,
            "time_delta_ms": np.nan, "gps_gap_ms": np.nan,
            "match_status": "rejected_no_gps", "position_method": "none",
            "source_type_detection": d.get("source_type", "json_detection"),
            "source_type_position": None,
        })

        k = int(np.searchsorted(t_good, t)) if len(t_good) else 0
        has_prev, has_next = k > 0, k < len(t_good)

        if has_prev and has_next and (t_good[k] - t_good[k - 1]) <= max_gap:
            t0, t1 = t_good[k - 1], t_good[k]
            w = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            lat = lat_good[k - 1] + w * (lat_good[k] - lat_good[k - 1])
            lon = lon_good[k - 1] + w * (lon_good[k] - lon_good[k - 1])
            out.update({
                "vehicle_latitude_deg": lat, "vehicle_longitude_deg": lon,
                "time_delta_ms": min(t - t0, t1 - t) / 1e6, "gps_gap_ms": (t1 - t0) / 1e6,
                "match_status": "accepted", "position_method": "interpolated",
                "source_type_position": src_good[k],
            })
        else:
            cand = [j for j in (k - 1, k) if 0 <= j < len(t_good)]
            if cand:
                j = min(cand, key=lambda j: abs(t_good[j] - t))
                if abs(t_good[j] - t) <= near_tol:
                    out.update({
                        "vehicle_latitude_deg": lat_good[j], "vehicle_longitude_deg": lon_good[j],
                        "time_delta_ms": abs(t_good[j] - t) / 1e6,
                        "match_status": "accepted", "position_method": "nearest",
                        "source_type_position": src_good[j],
                    })
            if out["match_status"] != "accepted" and len(t_all):
                # 근처에 GPS 샘플 자체는 있었는데 품질 탈락이었다면 invalid_fix로 구분
                ka = int(np.searchsorted(t_all, t))
                near_any = any(0 <= j < len(t_all) and abs(t_all[j] - t) <= near_tol for j in (ka - 1, ka))
                if near_any:
                    out["match_status"] = "rejected_invalid_fix"

        # 카메라 앞쪽 거리 보정(C5)은 실측 후 적용 예정 → 지금은 차량 위치 = 포트홀 위치
        out["pothole_latitude_deg"] = out["vehicle_latitude_deg"]
        out["pothole_longitude_deg"] = out["vehicle_longitude_deg"]
        rows.append(out)

    if not rows:
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    return pd.DataFrame(rows)[OUTPUT_COLUMNS]


# ----------------------------------------------------------------------
# C4. 신뢰도 가중 병합
# ----------------------------------------------------------------------
def _summarize_group(sub: pd.DataFrame) -> pd.Series:
    """묶음 → 대표 1행: 위치는 신뢰도 가중 평균, 나머지 열은 최고 신뢰도 검출 값."""
    w = sub["confidence"].to_numpy(dtype=float)
    rep = sub.sort_values("confidence", ascending=False).iloc[0].copy()
    rep["pothole_latitude_deg"] = float(np.average(sub["pothole_latitude_deg"], weights=w))
    rep["pothole_longitude_deg"] = float(np.average(sub["pothole_longitude_deg"], weights=w))
    rep["detection_count"] = int(sub["detection_count"].sum()) if "detection_count" in sub else len(sub)
    rep["_weight"] = float(w.sum())
    if rep["detection_count"] > 1 and "weighted_merge" not in str(rep["position_method"]):
        rep["position_method"] = f"{rep['position_method']}+weighted_merge"
    return rep


def merge_weighted(events: pd.DataFrame, merge_m: float, track_gap_ms: float = 600.0) -> pd.DataFrame:
    """
    (a) 시간 묶음: 프레임 시각 순으로 보며 직전 검출과 간격이 track_gap_ms 이하이면 같은 포트홀로 본다.
        (한 포트홀이 화면에 보이는 동안 여러 프레임에서 잡히고, 그 사이 차가 수 m 이동하므로
         거리만으로는 같은 포트홀을 묶지 못한다.)
    (b) 거리 병합: 묶음 대표 위치끼리 merge_m 이내면 합친다(같은 곳을 다시 지나간 경우).
    위치는 모두 신뢰도 가중 평균.
    """
    acc = events[events["match_status"] == "accepted"].copy()
    if acc.empty:
        acc["detection_count"] = pd.Series(dtype=int)
        return acc
    if merge_m <= 0 and track_gap_ms <= 0:
        acc["detection_count"] = 1
        return acc

    # (a) 시간 묶음
    acc = acc.sort_values("frame_captured_mono_ns").reset_index(drop=True)
    acc["detection_count"] = 1
    gap_ns = track_gap_ms * 1e6
    tracks, cur, last_t = [], [], None
    for idx, t in acc["frame_captured_mono_ns"].items():
        if cur and (t - last_t) > gap_ns:
            tracks.append(cur)
            cur = []
        cur.append(idx)
        last_t = t
    if cur:
        tracks.append(cur)
    reps = pd.DataFrame([_summarize_group(acc.loc[m]) for m in tracks])

    # (b) 거리 병합 (가중치 큰 묶음부터 씨앗)
    if merge_m > 0 and len(reps) > 1:
        reps = reps.sort_values("_weight", ascending=False).reset_index(drop=True)
        groups, seeds = [], []
        for idx, row in reps.iterrows():
            for g, (slat, slon) in zip(groups, seeds):
                if haversine_m(row["pothole_latitude_deg"], row["pothole_longitude_deg"], slat, slon) <= merge_m:
                    g.append(idx)
                    break
            else:
                groups.append([idx])
                seeds.append((row["pothole_latitude_deg"], row["pothole_longitude_deg"]))
        merged = []
        for g in groups:
            sub = reps.loc[g]
            if len(sub) == 1:
                merged.append(sub.iloc[0])
                continue
            w = sub["_weight"].to_numpy(dtype=float)
            rep = sub.iloc[0].copy()
            rep["pothole_latitude_deg"] = float(np.average(sub["pothole_latitude_deg"], weights=w))
            rep["pothole_longitude_deg"] = float(np.average(sub["pothole_longitude_deg"], weights=w))
            rep["detection_count"] = int(sub["detection_count"].sum())
            rep["_weight"] = float(w.sum())
            merged.append(rep)
        reps = pd.DataFrame(merged)

    return reps.drop(columns=["_weight"]).sort_values("frame_captured_mono_ns")
