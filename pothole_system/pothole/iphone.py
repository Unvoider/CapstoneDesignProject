"""
아이폰 카메라 수신 (표준 라이브러리만 사용).

연결: 아이폰 '개인용 핫스팟'을 켜고 USB로 노트북에 연결 → 노트북이 172.20.10.x 주소를 받는다.
  - http://<노트북IP>:8080   준비 페이지 (최초 1회: 인증서 다운로드·설치 안내)
  - https://<노트북IP>:8443  카메라 페이지 (Safari에서 열고 '시작')

시각 처리: 페이지가 /time 을 여러 번 호출해 아이폰 시계와 노트북 time.monotonic_ns() 의 차이를
가장 왕복이 짧은 값으로 추정하고(NTP 방식), 프레임마다 '촬영 시각(노트북 시계 기준)'을 함께 보낸다.
→ 프레임 시각이 GPS 기록과 같은 시계가 되므로 기존 시각 동기화·위치 보정을 그대로 쓴다.
"""

import json
import logging
import socket
import ssl
import statistics
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from . import config

logger = logging.getLogger("iphone")
CERT_DIR = config.ROOT / "certs"


def local_ips():
    ips = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    hot = sorted(ip for ip in ips if ip.startswith("172.20.10."))
    return hot, sorted(ips - set(hot))


PAGE = r"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1">
<title>포트홀 카메라</title>
<style>body{font-family:-apple-system,sans-serif;margin:0;background:#111;color:#eee}
#bar{padding:10px 14px;font-size:15px}button{font-size:20px;padding:12px 22px;margin:8px 14px;border-radius:10px;border:0;background:#0a84ff;color:#fff}
video{width:100%;max-height:60vh;background:#000}#st{font-family:ui-monospace,monospace;font-size:14px;white-space:pre;padding:0 14px}</style></head>
<body><div id="bar">포트홀 검출 카메라 — 휴대폰을 가로로 거치하고 <b>시작</b>을 누르세요. 화면을 끄지 마세요.</div>
<button id="go">시작</button><video id="v" autoplay muted playsinline></video><div id="st">대기 중</div>
<canvas id="c" style="display:none"></canvas>
<script>
const W=__W__,H=__H__,Q=__Q__;
const v=document.getElementById('v'),c=document.getElementById('c'),st=document.getElementById('st');
let off=null,rtt=null,seq=0,sent=0,errs=0,t0=0,running=false,tsSrc='?',wake=null;
async function sync(n){let best=null;for(let i=0;i<n;i++){const a=performance.now();
 const r=await fetch('/time',{cache:'no-store'});const j=await r.json();const b=performance.now();
 const d=b-a,o=j.mono_ms-(a+b)/2;if(!best||d<best.d)best={d,o};}off=best.o;rtt=best.d;}
function nextFrame(){return new Promise(res=>{if(v.requestVideoFrameCallback){v.requestVideoFrameCallback((now,m)=>{
 if(m.captureTime!==undefined){tsSrc='captureTime';res(m.captureTime);}else{tsSrc='callback';res(now);}});}
 else requestAnimationFrame(()=>{tsSrc='raf';res(performance.now());});});}
async function loop(){while(running){const t=await nextFrame();
 c.width=v.videoWidth;c.height=v.videoHeight;c.getContext('2d').drawImage(v,0,0);
 const blob=await new Promise(r=>c.toBlob(r,'image/jpeg',Q));
 try{const r=await fetch('/frame',{method:'POST',body:blob,headers:{'X-Seq':String(seq++),
  'X-Capture-Ms':(t+off).toFixed(3),'X-Rtt-Ms':rtt.toFixed(2),'X-Ts-Src':tsSrc}});
  if(r.ok)sent++;else errs++;}catch(e){errs++;await new Promise(r=>setTimeout(r,500));}
 const s=(performance.now()-t0)/1000;
 st.textContent=`전송 ${sent}프레임  ${(sent/s).toFixed(1)}fps  오류 ${errs}\n해상도 ${v.videoWidth}x${v.videoHeight}  시계 왕복 ${rtt.toFixed(1)}ms\n시각 출처 ${tsSrc}  화면 유지 ${wake?'켜짐':'꺼짐'}`;}}
document.getElementById('go').onclick=async()=>{
 try{const s=await navigator.mediaDevices.getUserMedia({audio:false,video:{facingMode:{ideal:'environment'},width:{ideal:W},height:{ideal:H}}});
  v.srcObject=s;await v.play();}catch(e){st.textContent='카메라 열기 실패: '+e;return;}
 try{wake=await navigator.wakeLock.request('screen');}catch(e){wake=null;}
 await sync(10);setInterval(()=>sync(6).catch(()=>{}),15000);
 running=true;t0=performance.now();document.getElementById('go').style.display='none';loop();};
document.addEventListener('visibilitychange',async()=>{if(document.visibilityState==='visible'&&running){try{wake=await navigator.wakeLock.request('screen');}catch(e){}}});
</script></body></html>"""

SETUP = """<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>준비</title><style>body{font-family:-apple-system,sans-serif;padding:18px;line-height:1.6;font-size:17px}a{font-size:20px}</style></head><body>
<h2>포트홀 카메라 준비 (최초 1회)</h2>
<ol><li><a href="/ca.crt">인증서 내려받기</a> → '허용'</li>
<li>설정 앱 → 상단 '프로파일이 다운로드됨' → 설치</li>
<li>설정 → 일반 → 정보 → 맨 아래 '인증서 신뢰 설정' → 'Pothole Local CA' 켜기</li>
<li>Safari에서 <a href="https://__HOST__:__PORT__/">https://__HOST__:__PORT__/</a> 열기</li></ol>
<p>이미 설치했다면 4번만 하면 됩니다.</p></body></html>"""


class _Hub:
    """최신 프레임 1장 보관 + 통계."""

    def __init__(self):
        self.cond = threading.Condition()
        self.item = None          # (jpeg bytes, capture_mono_ns, recv_mono_ns, seq, rtt_ms, ts_src)
        self.new = False
        self.received = 0
        self.dropped = 0          # 읽기 전에 새 프레임으로 덮어쓴 수
        self.latency_ms = []      # 수신 시각 - 촬영 시각
        self.rtt_ms = []
        self.ts_src = None
        self.first_recv = None
        self.last_recv = None

    def put(self, jpeg, cap_ns, recv_ns, seq, rtt, ts_src):
        with self.cond:
            if self.new:
                self.dropped += 1
            self.item = (jpeg, cap_ns, recv_ns, seq, rtt, ts_src)
            self.new = True
            self.received += 1
            self.latency_ms.append((recv_ns - cap_ns) / 1e6)
            self.rtt_ms.append(rtt)
            self.ts_src = ts_src
            self.first_recv = self.first_recv or recv_ns
            self.last_recv = recv_ns
            self.cond.notify_all()

    def get(self, timeout):
        with self.cond:
            if not self.cond.wait_for(lambda: self.new, timeout=timeout):
                return None
            self.new = False
            return self.item

    def stats(self):
        lat = self.latency_ms[10:] or self.latency_ms     # 시작 직후 값 제외
        dur = ((self.last_recv or 0) - (self.first_recv or 0)) / 1e9
        q = lambda a, p: round(float(np.percentile(a, p)), 1) if a else None
        return {
            "received_frames": self.received, "dropped_before_read": self.dropped,
            "receive_fps": round((self.received - 1) / dur, 2) if dur > 0 else None,
            "latency_ms_median": q(lat, 50), "latency_ms_p95": q(lat, 95), "latency_ms_max": q(lat, 100),
            "clock_rtt_ms_median": round(statistics.median(self.rtt_ms), 2) if self.rtt_ms else None,
            "capture_time_source": self.ts_src,
        }


def _handler(hub, icfg, https):
    page = (PAGE.replace("__W__", str(icfg["width"])).replace("__H__", str(icfg["height"]))
            .replace("__Q__", str(icfg["jpeg_quality"]))).encode("utf-8")

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True     # 작은 응답이 40ms씩 묶여 늦어지는 것 방지

        def log_message(self, fmt, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/ca.crt"):
                self._send(200, (CERT_DIR / "ca.crt").read_bytes(), "application/x-x509-ca-cert")
            elif not https:
                host = self.headers.get("Host", "").split(":")[0] or "172.20.10.2"
                body = SETUP.replace("__HOST__", host).replace("__PORT__", str(icfg["port"]))
                self._send(200, body.encode("utf-8"), "text/html; charset=utf-8")
            elif self.path.startswith("/time"):
                self._send(200, json.dumps({"mono_ms": time.monotonic_ns() / 1e6}).encode(), "application/json")
            else:
                self._send(200, page, "text/html; charset=utf-8")

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(n)
            recv_ns = time.monotonic_ns()
            if https and self.path.startswith("/frame") and n > 0:
                try:
                    cap_ns = int(float(self.headers["X-Capture-Ms"]) * 1e6)
                    hub.put(body, cap_ns, recv_ns, int(self.headers.get("X-Seq", "0")),
                            float(self.headers.get("X-Rtt-Ms", "nan")), self.headers.get("X-Ts-Src", "?"))
                except (KeyError, ValueError):
                    pass
            self._send(204 if https else 404, b"", "text/plain")

    return H


class IphoneSource:
    """camera.open_source('iphone') 가 돌려주는 소스. CvSource와 같은 read()/release()."""

    def __init__(self, icfg: dict, first_frame_timeout_s: float = 300):
        for f in ("ca.crt", "server.crt", "server.key"):
            if not (CERT_DIR / f).exists():
                raise RuntimeError(f"인증서 파일이 없습니다: {CERT_DIR / f}")
        self.icfg = icfg
        self.hub = _Hub()
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(CERT_DIR / "server.crt", CERT_DIR / "server.key")
        self.https = ThreadingHTTPServer(("0.0.0.0", icfg["port"]), _handler(self.hub, icfg, True))
        self.https.socket = ctx.wrap_socket(self.https.socket, server_side=True)
        self.http = ThreadingHTTPServer(("0.0.0.0", icfg["setup_port"]), _handler(self.hub, icfg, False))
        for s in (self.https, self.http):
            threading.Thread(target=s.serve_forever, daemon=True).start()

        hot, other = local_ips()
        if hot:
            for ip in hot:
                logger.info(f"아이폰 Safari에서 열기:  https://{ip}:{icfg['port']}   (최초 1회 준비: http://{ip}:{icfg['setup_port']})")
        else:
            logger.warning("아이폰 핫스팟 주소(172.20.10.x)가 없습니다. 개인용 핫스팟 켜기 → USB 연결 → '신뢰'를 확인하세요. "
                           f"다른 주소: {', '.join(other) or '없음'}")
        logger.info("첫 프레임 대기 중 (Ctrl+C 로 취소)")
        item = self.hub.get(first_frame_timeout_s)
        if item is None:
            self.release()
            raise RuntimeError("아이폰에서 프레임이 오지 않았습니다.")
        frame = self._decode(item[0])
        self.height, self.width = frame.shape[:2]
        self.fps = 15.0
        self._pending = (frame, item)
        logger.info(f"아이폰 연결됨: {self.width}x{self.height}, 시각 출처={item[5]}")

    @staticmethod
    def _decode(jpeg):
        return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)

    def read(self, timeout_s: float | None = None):
        """다음 프레임. timeout_s 를 주면 그 시간 안에 없을 때 None (운행 중에는 계속 기다림)."""
        if self._pending:
            frame, item = self._pending
            self._pending = None
        else:
            waited = 0.0
            while True:
                step = 5.0 if timeout_s is None else min(5.0, timeout_s - waited)
                item = self.hub.get(timeout=step)
                if item is not None:
                    break
                waited += step
                if timeout_s is not None and waited >= timeout_s:
                    return None
                logger.warning("아이폰 프레임 5초 이상 없음 (Safari 화면이 켜져 있는지 확인)")
            frame = self._decode(item[0])
        cap_ns = item[1]
        wall = time.time() - (time.monotonic_ns() - cap_ns) / 1e9
        return frame, cap_ns, wall

    def stats(self):
        return self.hub.stats()

    def release(self):
        for s in (self.https, self.http):
            try:
                s.shutdown()
                s.server_close()
            except Exception:
                pass


def test(icfg: dict, duration_s: float, show: bool = True) -> dict:
    """연결 시험: 프레임을 받아 화면에 보여주고, 초당 프레임 수·전송 지연을 기록한다."""
    src = IphoneSource(icfg)
    t_end = time.monotonic() + duration_s
    n = 0
    try:
        while time.monotonic() < t_end:
            got = src.read(timeout_s=max(0.1, t_end - time.monotonic()))
            if got is None:
                break
            frame, cap_ns, _ = got
            n += 1
            if show:
                st = src.stats()
                lat = (time.monotonic_ns() - cap_ns) / 1e6
                cv2.putText(frame, f"recv {st['received_frames']}  {st['receive_fps'] or 0:.1f}fps  "
                                   f"delay {lat:.0f}ms  rtt {st['clock_rtt_ms_median'] or 0:.1f}ms",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.imshow("iPhone test (q: quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        st = src.stats()
        st.update({"frame_size": [src.width, src.height], "displayed_frames": n})
        src.release()
        cv2.destroyAllWindows()
    return st
