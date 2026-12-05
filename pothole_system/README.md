# 포트홀 검출 위치 연동·지도화 (pothole_gps)

팀 Best7 검출 모델을 수정 없이 감싸서, 주행 중 검출된 포트홀에 GPS 위치를 붙이고 운행이 끝나면 결과 지도로 보여주는 프로그램.

## 구성
- 노트북 (Windows, NVIDIA GPU 권장)
- 카메라: 아이폰 (USB 개인용 핫스팟 연결) 또는 USB 웹캠·녹화 영상
- GPS: Quectel LC29H 보드 (USB, CP210x 드라이버 필요)

## 설치
```
cd pothole_system
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```
- 팀 검출 프로그램 `pothole_pipeline.py`와 모델 `best7.pt`는 저장소 루트의 파일을 그대로 사용함 (경로는 `config.toml [model]`)
- 모든 설정은 `config.toml` 하나에서 바꿈

## 실행
| 파일 | 하는 일 |
|---|---|
| `check.bat` | GPS·카메라·모델(GPU) 연결 점검 |
| `iphone.bat` | 아이폰 카메라 연결 시험 |
| `run.bat` | 운행 시작 (화면에서 q로 종료, 종료하면 지도 자동 생성) |
| `map.bat` | 가장 최근 운행으로 지도 다시 만들기 (`--run 폴더`로 지정 가능) |
| `view.bat` | 만들어 둔 결과 지도 열기 |

## 아이폰 연결 (최초 1회)
1. 아이폰 개인용 핫스팟 켜기 → USB로 노트북 연결 → '신뢰'
2. `iphone.bat` 실행 → 콘솔에 나온 `http://172.20.10.x:8080` 을 Safari로 열어 인증서 설치
3. 설정 → 일반 → 정보 → 인증서 신뢰 설정에서 'Pothole Local CA' 켜기
4. 이후에는 `https://172.20.10.x:8443` 페이지만 열면 됨 (자동 잠금 끄고 가로로 거치)
- 인증서(`certs/`)는 처음 실행할 때 자동으로 만들어지며 저장소에는 올리지 않음

## 결과
운행마다 `data/runs/run_날짜_시각/` 폴더가 생김
- `raw/` 운행 중 원본 기록 (GPS, 검출, 원본 영상, 프레임별 촬영 시각)
- `out/` 결과 (포트홀 목록 `potholes.csv`, 결과 지도 `pothole_map.html`·`.png`, 핀별 검출 사진)

## 위치 보정
| 단계 | 내용 |
|---|---|
| C1 | GPS 시각을 위성 시각 기준으로 다시 계산 (읽기 지연 제거) |
| C2 | 위치 미확정·위성 부족·HDOP 높음·튀는 좌표 제외 |
| C3 | 검출 시각 앞뒤 GPS 사이 시간 보간 |
| C5 | 카메라 앞쪽 거리만큼 진행 방향으로 이동 (줄자 측정값 사용, `config.toml [c5]`) |
| C4 | 같은 포트홀의 연속 검출을 하나로 병합 |

- C5 값은 차량·거치 위치마다 다름: 운행 화면의 빨간 선·주황 선에 걸리는 땅까지 거리를 줄자로 재서 `[field]`에 넣고, `[c5]` 주석의 식으로 계산
