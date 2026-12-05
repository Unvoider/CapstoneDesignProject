"""
결과 지도 이미지(PNG): OpenStreetMap 배경 위에 주행 경로와 포트홀 번호를 그린 한 장짜리 그림.
보고서·발표·메신저 공유용. (HTML 지도는 확대·레이어 전환용으로 view.bat 으로 연다)

OSM 타일 사용 정책에 맞춰
  - 프로그램을 밝히는 User-Agent 를 보내고
  - 받은 타일은 data/tile_cache 에 저장해 같은 타일을 다시 받지 않으며
  - 지도 한 장에 필요한 수십 장만 받는다(미리 대량으로 받지 않음).
타일을 받지 못하면(인터넷 없음 등) 흰 배경에 경로·포트홀만 그린다.
"""

import logging
import math
import urllib.request
from io import BytesIO
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from . import config

logger = logging.getLogger("mapimage")

TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
USER_AGENT = "pothole-system/1.0 (capstone project; https://github.com/Unvoider/CapstoneDesignProject)"
TILE = 256
CACHE_DIR = config.DATA_DIR / "tile_cache"


def _world_px(lat, lon, z):
    n = TILE * (2 ** z)
    x = (lon + 180.0) / 360.0 * n
    lat_r = math.radians(max(min(lat, 85.0511), -85.0511))
    y = (1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) / 2.0 * n
    return x, y


def _fetch_tile(z, x, y, timeout=5):
    path = CACHE_DIR / str(z) / str(x) / f"{y}.png"
    if path.exists():
        return Image.open(path).convert("RGB")
    req = urllib.request.Request(TILE_URL.format(z=z, x=x, y=y), headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return Image.open(BytesIO(data)).convert("RGB")


def _font(size):
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def make_image(gps_csv: str, potholes_csv: str, out_png: str,
               width: int = 1600, height: int = 1000, pad: int = 80, max_zoom: int = 18) -> dict:
    gps = pd.read_csv(gps_csv).dropna(subset=["latitude_deg", "longitude_deg"])
    holes = pd.read_csv(potholes_csv) if Path(potholes_csv).exists() else pd.DataFrame()
    if len(holes):
        holes = holes.dropna(subset=["pothole_latitude_deg", "pothole_longitude_deg"])
    lats = list(gps["latitude_deg"]) + (list(holes["pothole_latitude_deg"]) if len(holes) else [])
    lons = list(gps["longitude_deg"]) + (list(holes["pothole_longitude_deg"]) if len(holes) else [])

    # 경로 전체가 들어가는 가장 큰 확대 단계
    zoom = max_zoom
    while zoom > 2:
        xs, ys = zip(*[_world_px(a, o, zoom) for a, o in zip(lats, lons)])
        if max(xs) - min(xs) <= width - 2 * pad and max(ys) - min(ys) <= height - 2 * pad:
            break
        zoom -= 1
    xs, ys = zip(*[_world_px(a, o, zoom) for a, o in zip(lats, lons)])
    left = (max(xs) + min(xs)) / 2 - width / 2
    top = (max(ys) + min(ys)) / 2 - height / 2

    img = Image.new("RGB", (width, height), (242, 242, 242))
    tiles_ok, tiles_fail, online = 0, 0, True
    for tx in range(int(left // TILE), int((left + width) // TILE) + 1):
        for ty in range(int(top // TILE), int((top + height) // TILE) + 1):
            if ty < 0 or ty >= 2 ** zoom:
                continue
            path = CACHE_DIR / str(zoom) / str(tx % (2 ** zoom)) / f"{ty}.png"
            if not online and not path.exists():
                tiles_fail += 1
                continue
            try:
                tile = _fetch_tile(zoom, tx % (2 ** zoom), ty)
                img.paste(tile, (int(tx * TILE - left), int(ty * TILE - top)))
                tiles_ok += 1
            except Exception as e:      # 인터넷 없음·차단 등 → 더 받지 않고 배경 없이 계속
                tiles_fail += 1
                online = False
                last_err = e
    if tiles_fail:
        logger.warning(f"배경 타일 {tiles_fail}장 받지 못함 ({last_err}) → 받은 타일만 표시 "
                       f"(인터넷 연결 후 map.bat 으로 다시 만들 수 있음)")

    draw = ImageDraw.Draw(img, "RGBA")
    to_img = lambda a, o: (lambda p: (p[0] - left, p[1] - top))(_world_px(a, o, zoom))
    route = [to_img(a, o) for a, o in zip(gps["latitude_deg"], gps["longitude_deg"])]
    if len(route) > 1:
        draw.line(route, fill=(0, 90, 255, 220), width=6, joint="curve")
    if route:
        sx, sy = route[0]
        draw.ellipse([sx - 9, sy - 9, sx + 9, sy + 9], fill=(30, 160, 60, 255), outline="white", width=3)

    num_font = _font(22)
    for i, (_, h) in enumerate(holes.iterrows(), start=1):
        x, y = to_img(h["pothole_latitude_deg"], h["pothole_longitude_deg"])
        r = 17
        draw.ellipse([x - r, y - r, x + r, y + r], fill=(220, 30, 30, 240), outline="white", width=3)
        draw.text((x, y), str(i), fill="white", font=num_font, anchor="mm")

    # 범례·출처
    small = _font(18)
    legend = f"route (start: green)   potholes: {len(holes)}"
    draw.rectangle([10, 10, 30 + draw.textlength(legend, font=small), 44], fill=(255, 255, 255, 220))
    draw.text((20, 27), legend, fill=(30, 30, 30), font=small, anchor="lm")
    attr = "(c) OpenStreetMap contributors"
    tw = draw.textlength(attr, font=small)
    draw.rectangle([width - tw - 24, height - 34, width - 4, height - 4], fill=(255, 255, 255, 220))
    draw.text((width - 14, height - 19), attr, fill=(60, 60, 60), font=small, anchor="rm")

    img.save(out_png)
    return {"zoom": zoom, "tiles": tiles_ok, "tiles_failed": tiles_fail, "potholes": len(holes)}
