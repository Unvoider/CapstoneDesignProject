"""지도 생성: 배경 지도(OpenStreetMap / 위성 사진) 위에 주행 경로와 포트홀 마커."""

import html

import folium
import pandas as pd


# 배경 지도 (지도를 열 때 브라우저가 인터넷에서 타일을 받아옴)
BASEMAPS = {
    "osm": {
        "name": "지도 (OpenStreetMap)",
        "tiles": "OpenStreetMap",
        "attr": None,
    },
    "satellite": {
        "name": "위성 사진 (Esri)",
        "tiles": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "attr": "Tiles &copy; Esri &mdash; Source: Esri, Maxar, Earthstar Geographics, and the GIS User Community",
    },
}


def _add_basemaps(map_object, first: str):
    """선택한 배경을 기본으로, 나머지는 우측 상단 레이어 버튼으로 전환."""
    order = [first] + [k for k in BASEMAPS if k != first]
    for key in order:
        cfg = BASEMAPS[key]
        kwargs = {"name": cfg["name"], "max_zoom": 19, "control": True, "show": key == first}
        if cfg["attr"]:
            kwargs["attr"] = cfg["attr"]
        folium.TileLayer(tiles=cfg["tiles"], **kwargs).add_to(map_object)


def make_map(gps_csv: str, events_csv: str, out_html: str, basemap: str = "osm"):
    if basemap not in BASEMAPS:
        raise ValueError(f"basemap은 {list(BASEMAPS)} 중 하나여야 합니다: {basemap}")

    gps = pd.read_csv(gps_csv).dropna(subset=["latitude_deg", "longitude_deg"])
    events = pd.read_csv(events_csv)
    events = events[events["match_status"] == "accepted"]

    if gps.empty:
        raise ValueError("gps.csv에 유효한 좌표가 없습니다.")

    center = [gps.iloc[0]["latitude_deg"], gps.iloc[0]["longitude_deg"]]
    map_object = folium.Map(location=center, zoom_start=17, tiles=None, max_zoom=19)
    _add_basemaps(map_object, basemap)

    route = gps[["latitude_deg", "longitude_deg"]].values.tolist()
    route_layer = folium.FeatureGroup(name="주행 경로")
    folium.PolyLine(route, color="blue", weight=4, opacity=0.8, tooltip="driving route").add_to(route_layer)
    route_layer.add_to(map_object)

    pothole_layer = folium.FeatureGroup(name="포트홀")
    for _, row in events.iterrows():
        popup = (
            f"<b>event_id:</b> {html.escape(str(row['event_id']))}<br>"
            f"<b>confidence:</b> {float(row['confidence']):.2f}<br>"
            f"<b>time_delta_ms:</b> {float(row['time_delta_ms']):.1f}<br>"
            f"<b>bbox:</b> ({row['bbox_x1_px']}, {row['bbox_y1_px']}, "
            f"{row['bbox_x2_px']}, {row['bbox_y2_px']})"
        )
        if "detection_count" in row and pd.notna(row["detection_count"]):
            popup += f"<br><b>detections merged:</b> {int(row['detection_count'])}"

        folium.Marker(
            location=[row["pothole_latitude_deg"], row["pothole_longitude_deg"]],
            popup=folium.Popup(popup, max_width=350),
            tooltip=str(row["event_id"]),
            icon=folium.Icon(color="red", icon="info-sign"),
        ).add_to(pothole_layer)
    pothole_layer.add_to(map_object)

    folium.LayerControl(collapsed=False).add_to(map_object)
    map_object.fit_bounds(route, max_zoom=18)
    map_object.save(out_html)
