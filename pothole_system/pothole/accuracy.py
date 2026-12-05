"""
위치 정확도 보정 C1~C5.

적용 순서 (postprocess.py에서 호출)
  C1. GPS 시각 재계산   rebase_gps_time()
  C2. GPS 품질 필터      filter_gps_quality()
  C3. 시간 보간 매칭     match_interpolated()
  C5. 카메라 앞쪽 거리  apply_forward_offset()   (config.toml [c5] enabled = true 일 때, C3 다음)
  C4. 신뢰도 가중 병합   merge_weighted()

설정값은 config.toml [accuracy]·[c5], 적용 내역은 운행 폴더 out/summary.json 에 기록된다.
C5 의 값(ground_a, horizon_y)은 화면 기준선 두 곳의 줄자 측정값으로 정한다 (config.toml [c5] 참고).

추가 개선 후보: GPS 출력 5~10Hz, 측량 기준점으로 절대 위치 오차 확인
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

CORRECTIONS_VERSION = "field-1"   # 2026-12-05 실측: C5 줄자 모델 적용 (pre-field-1 → field-1)   # 설정값은 config.toml [accuracy]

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
# C5. 카메라 앞쪽 거리
# ----------------------------------------------------------------------
def ground_distance_m(y_norm, a: float, horizon_y: float, max_m: float = 40.0):
    """
    평평한 도로 가정: 화면 속 높이(y_norm = y / 화면 높이, 아래로 갈수록 큼)와
    'GPS 안테나 바로 아래 땅'에서 그 지점까지의 앞쪽 거리 d 사이에는
        d = a / (y_norm - horizon_y)
    관계가 있다(horizon_y = 지평선 높이). 지평선 근처·위쪽은 거리가 발산하므로 max_m 에서 자른다.
    """
    y = np.asarray(y_norm, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = a / (y - horizon_y)
    return np.where((y - horizon_y) > 1e-6, np.minimum(d, max_m), max_m)


def fit_ground_model(y_norm, d_m) -> dict:
    """
    (화면 높이, 실제 거리) 쌍으로 a, horizon_y 를 구한다. 1/d = (y - horizon_y)/a 가 y 에 대한 직선이므로
    1/d 를 y 로 직선 맞춤한다(점이 2개면 정확히 지나간다).
    """
    y, d = np.asarray(y_norm, float), np.asarray(d_m, float)
    ok = np.isfinite(y) & np.isfinite(d) & (d > 0)
    y, d = y[ok], d[ok]
    if len(y) < 2 or np.ptp(y) < 1e-3:
        return {"ok": False, "reason": "서로 다른 높이의 점이 2개 이상 필요"}
    p, q = np.polyfit(y, 1.0 / d, 1)
    if p <= 0:
        return {"ok": False, "reason": "화면 아래로 갈수록 가까워져야 하는데 반대로 맞춰짐"}
    a, hy = 1.0 / p, -q / p
    resid = d - ground_distance_m(y, a, hy, max_m=1e9)
    return {"ok": True, "ground_a": round(float(a), 4), "horizon_y": round(float(hy), 4), "points": int(len(y)),
            "residual_m_rms": round(float(np.sqrt(np.mean(resid ** 2))), 3),
            "residual_m_max": round(float(np.abs(resid).max()), 3)}


def _heading_at(gps: pd.DataFrame, t_ns: np.ndarray):
    """품질 통과 GPS 의 진행 방향·속도를 시각 t 로 보간 (방향은 sin/cos 로 보간해 359°→1° 경계 처리)."""
    good = gps[gps["quality_ok"]].sort_values("host_mono_ns")
    if good.empty:
        return np.full(len(t_ns), np.nan), np.full(len(t_ns), np.nan)
    t = good["host_mono_ns"].to_numpy(float)
    h = np.radians(good["heading_deg"].fillna(0).to_numpy(float))
    s = np.interp(t_ns, t, np.sin(h))
    c = np.interp(t_ns, t, np.cos(h))
    v = np.interp(t_ns, t, good["speed_mps"].fillna(0).to_numpy(float))
    return np.degrees(np.arctan2(s, c)) % 360, v


def apply_forward_offset(events: pd.DataFrame, gps: pd.DataFrame, c5: dict) -> tuple[pd.DataFrame, dict]:
    """
    검출 박스 아래 끝(포트홀의 차에 가까운 쪽) 높이로 앞쪽 거리를 구해,
    포트홀 위치를 차량 위치에서 진행 방향으로 그만큼 옮긴다.
    속도가 min_speed_mps 미만이면 GPS 진행 방향을 믿을 수 없어 옮기지 않는다.
    """
    ev = events.copy()
    ev["forward_m"] = 0.0
    acc = ev["match_status"] == "accepted"
    info = {"applied": False}
    if not acc.any():
        return ev, info
    t = ev.loc[acc, "frame_captured_mono_ns"].to_numpy(float)
    heading, speed = _heading_at(gps, t)
    hpx = ev.loc[acc, "image_height_px"].astype(float).replace(0, np.nan).to_numpy()
    y = ev.loc[acc, "bbox_y2_px"].to_numpy(float) / hpx
    d = ground_distance_m(y, c5["ground_a"], c5["horizon_y"], c5.get("max_m", 40.0))
    move = np.isfinite(heading) & (speed >= c5.get("min_speed_mps", 1.5)) & np.isfinite(d)
    d = np.where(move, d, 0.0)
    lat = ev.loc[acc, "vehicle_latitude_deg"].to_numpy(float)
    lon = ev.loc[acc, "vehicle_longitude_deg"].to_numpy(float)
    hr = np.radians(np.nan_to_num(heading))
    ev.loc[acc, "pothole_latitude_deg"] = lat + d * np.cos(hr) / 111_320.0
    ev.loc[acc, "pothole_longitude_deg"] = lon + d * np.sin(hr) / (111_320.0 * np.cos(np.radians(lat)))
    ev.loc[acc, "forward_m"] = np.round(d, 2)
    moved = ev.index[acc][move]
    ev.loc[moved, "position_method"] = ev.loc[moved, "position_method"].astype(str) + "+forward"
    info = {"applied": True, "moved": int(move.sum()), "not_moved_low_speed": int((~move).sum()),
            "forward_m_median": round(float(np.median(d[move])), 2) if move.any() else None,
            "ground_a": c5["ground_a"], "horizon_y": c5["horizon_y"]}
    return ev, info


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
