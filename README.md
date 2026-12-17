# robocam: 로봇팔 직캠 시스템

TV에서 재생 중인 단체 안무 영상을 로봇팔 끝의 USB 캠으로 촬영하며, 고른 멤버 한 명을 따라가 직캠을 만든다.

## 설치

```bash
uv venv .venv --python 3.10
uv pip install --python .venv/bin/python opencv-python numpy pyyaml pytest dynamixel-sdk ultralytics lap onnxruntime-gpu onnx
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

실행 환경은 `python scripts/record_env.py` 로 [ENV.md](ENV.md) 에 기록한다.

## 설정

[config/default.yaml](config/default.yaml) 이 기본값이다. 실행할 때 `--config my.yaml` 로 다른 파일을 겹치거나, `--set camera.width=1280` 처럼 값 하나를 덮어쓴다. 없는 키를 쓰면 오타 방지를 위해 오류가 난다.

## 단계별 실행

### 1단계: 캡처와 지연 측정

```bash
.venv/bin/python scripts/step1_capture.py                    # 웹캠, 화면 표시 (q 종료)
.venv/bin/python scripts/step1_capture.py --no-display --duration 15
.venv/bin/python scripts/step1_capture.py --consumer-ms 80   # 느린 소비자: 프레임은 버려져도 나이는 커지지 않아야 함
.venv/bin/python scripts/step1_capture.py --probe-exposure   # 노출 제어가 실제로 먹는지 밝기로 확인
.venv/bin/python scripts/step1_capture.py --g2g              # 카메라를 모니터에 향하게 하고 화면→캡처 지연
.venv/bin/python scripts/step1_capture.py --video a.mp4 --mode step
.venv/bin/python scripts/step1_capture.py --source synthetic
.venv/bin/python -m pytest
```

결과는 `runs/<시각>_step1/` 에 저장된다.

| 지표 | 의미 |
|---|---|
| `cap.interval` | 캡처 스레드가 실제로 받은 프레임 간격 (= 카메라 fps) |
| `cap.read_call` | `cap.read()` 대기 + MJPG 디코드 |
| `consumer.pickup_age` | 소비자가 프레임을 받는 순간 그 프레임의 나이 |
| `total.capture_to_done` | 캡처 완료부터 소비자 처리 끝까지 |
| `g2g.display_to_capture` | 모니터 표시부터 캡처 완료까지 (카메라 내부 지연 포함) |

### 2단계: YOLO + BoT-SORT 추적

```bash
.venv/bin/python scripts/step2_track.py                                  # 웹캠으로 TV 비추기
.venv/bin/python scripts/step2_track.py --video data/x.mp4               # 영상 파일 (실시간)
.venv/bin/python scripts/step2_track.py --video data/x.mp4 --mode step --compare-gmc --no-display
.venv/bin/python scripts/step2_track.py --source synthetic --gt          # YOLO 없이 정답 박스로
.venv/bin/python scripts/step2_track.py --set vision.model=models/yolo11s.pt
```

키: `q` 종료, `r` 추적기 초기화, `p` 일시정지. 모델 가중치는 처음 실행할 때 `models/` 에 받는다.

| 설정 | 의미 |
|---|---|
| `vision.tracker.gmc_method` | `sparseOptFlow`(영역 제한판) / `orb` / `sift` / `ecc` / `none` |
| `vision.tracker.gmc_region` | `tv`: TV 영역에서 사람 박스를 뺀 부분으로 전역 움직임 추정 / `full`: 프레임 전체 |
| `vision.tv.filter` | `auto`: TV 를 찾았을 때만 TV 밖 사람 제외 / `on` / `off` |
| `vision.scene_cut.*` | 장면 전환 임계값, 전환 시 추적기 초기화 여부 |

`--compare-gmc` 는 같은 검출로 GMC 설정 4가지를 함께 돌려 `ids`(만들어진 ID 수), `mean_len`(트랙 평균 길이), `frag`(끊겼다 이어진 횟수)를 비교한다. 정답 라벨 없이 보는 간접 지표다.

### 3단계: 대상 식별 + 대상 선택

```bash
.venv/bin/python scripts/step3_identify.py --video data/kuVNutQeBBA.mp4          # 숫자 키·클릭으로 선택
.venv/bin/python scripts/step3_identify.py --video data/kuVNutQeBBA.mp4 --mode step --no-display \
    --select-at 10:0.578,0.625 --crops-every 2                                  # 재현 가능한 예약 선택
.venv/bin/python scripts/step3_identify.py                                       # 웹캠
```

키: `1`~`9` 화면 왼쪽부터 n번째 사람, 마우스 클릭, `c` 해제, `r` 추적기 초기화, `p` 일시정지, `q` 종료.

| 상태 | 의미 |
|---|---|
| `CONFIRMED` | 대상 트랙 확정. 정상 추적 중 |
| `OCCLUDED` | 다른 사람과 겹침. 트랙만 따라가고 갤러리 갱신 금지, 분리되면 다시 확정 |
| `PENDING` | 후보는 있지만 확정 보류 (유사도·점수 차·투표 부족, 또는 선택 대기) |
| `LOST` | 확정 실패가 `identity.lost_after_s` 이상 지속 |

결과: `identity_log.csv`(프레임별 상태·박스), `identity_stats.json`, `target_crops.jpg`(확정 대상 크롭 모자이크).
특징 추출기는 `identity.features` 에서 켜고 끄거나 가중치를 바꾼다 (`reid`: Ultralytics yolo26*-reid.onnx, `hsv`: 상·하체 색 히스토그램).

### 4단계: 다이나믹셀 드라이버 (기본 dry-run)

```bash
.venv/bin/python scripts/step4_robot.py monitor            # 읽기 전용: 관절각·전압·온도·토크
.venv/bin/python scripts/step4_robot.py bus-latency        # 읽기 전용: Sync Read 왕복, FTDI latency timer
.venv/bin/python scripts/step4_robot.py record-limits      # 읽기 전용: 토크 끈 팔을 손으로 움직여 한계 기록
.venv/bin/python scripts/step4_robot.py dry-run --from-robot --inject-fault   # 모터에 아무것도 안 보냄
.venv/bin/python scripts/step4_robot.py torque-off         # 켜진 토크 해제. 팔을 받친 뒤 Enter 로 확인
```

실제 구동은 아래가 **모두** 만족돼야 실행된다. 하나라도 빠지면 이유를 출력하고 거부한다.

1. 명령행 `--enable-motion`
2. `robot.enable_motion: true`
3. 제어 관절 전부의 `joint_limits_deg`, `max_velocity_dps`, `max_accel_dps2`

```bash
.venv/bin/python scripts/step4_robot.py move-test --config config/robot_limits.yaml \
    --set robot.enable_motion=true --enable-motion --joint joint1 --amp-deg 5
```

모든 명령은 `SafetyLimiter`(관절 한계 클램프 → 속도·가속도 제한 → 한계 앞 감속 → 작업공간 검사)를 거친다.
명령 루프는 100Hz Sync Write(응답 대기 없음), 10Hz Sync Read. 0.3초 목표가 없으면 정지 유지,
통신 5회 연속 실패·예외·외부 요청이면 SAFE_STOP(기본: 토크 유지하고 측정 위치에 정지, 자동 복귀 없음).

FTDI latency timer 를 1ms 로 (Sync Read 16ms → 약 1~2ms):

```bash
echo 'ACTION=="add", SUBSYSTEM=="usb-serial", DRIVERS=="ftdi_sio", ATTR{latency_timer}="1"' | sudo tee /etc/udev/rules.d/99-dynamixel-latency.rules && sudo udevadm control --reload && sudo udevadm trigger
```

### 5단계: 라이브 카메라 뷰 + 머리(얼굴) 추적 (모터 미사용)

```bash
.venv/bin/python scripts/step5_face_view.py            # 웹캠 라이브 뷰 (config/face.yaml 자동 적용)
.venv/bin/python scripts/step5_face_view.py --robot    # 관절각도 함께 표시 (읽기 전용)
```

- 검출: `yolo26s-pose` (사람 박스 + 17 키포인트). 머리 위치는 눈·귀 → 코 → 어깨 → 박스 순으로 추정해
  뒤돌아도 위치를 낸다. 머리 박스 색: 초록 face, 하늘 nose, 주황 shoulders, 회색 box.
- 대상 선택·유지는 3단계 식별기를 그대로 쓴다. 선택 전에는 가장 큰 머리를 추천 후보로 표시(`a` 로 선택).
- `view` 창: 화면 중심 십자선과 대상 머리까지 오차(도). 화각을 실측(6단계)하기 전에는 `FOV est.` 표시.
- `crop` 창: 대상 머리 기준 디지털 크롭(7단계 출력 미리보기).
- 키: `1`~`9`·클릭·`a` 선택, `c` 해제, `r` 추적기 초기화, `s` 스냅샷, `p` 일시정지, `q` 종료,
  `[` `]` 노출 시간, `-` `=` 게인.
- 카메라: 시작 1.5초 프레임은 버린다(자동 WB 안정화 전 초록 프레임). 노출은 수동 32ms + 게인 64 가 기본
  (자동 노출이면 실내에서 24Hz 로 떨어짐). 어두우면 `=` 로 게인을 올린다.

### 6단계: 작업 자세와 카메라 보정

```bash
.venv/bin/python scripts/step6_calibrate.py teach-ready --enable-motion --set robot.enable_motion=true
                                     # 토크 끄고 손으로 자세 잡은 뒤 Enter → 그 자리에서 토크 켜고 저장
.venv/bin/python scripts/step6_calibrate.py save-ready      # 읽기 전용: 현재 자세를 작업 자세로 저장
.venv/bin/python scripts/step6_calibrate.py show            # 읽기 전용: 현재 자세·작업 자세·보정값
.venv/bin/python scripts/step6_calibrate.py go-ready --enable-motion --set robot.enable_motion=true
.venv/bin/python scripts/step6_calibrate.py calibrate --enable-motion --set robot.enable_motion=true
```

- `calibrate`: joint1·joint4 를 ±3° 돌려 배경 이동량(특징점 광류 + RANSAC)을 재고 초점거리·화각, 방향 부호
  (`servo.pan_dir`, `servo.tilt_dir`), 카메라 롤을 계산해 `config/camera_calib.yaml` 에 저장.
- `go-ready`: 작업 자세(`config/robot_ready.yaml`)로 이동. 현재 자세가 한계 밖이면 거부하고,
  `--allow-outside-start` 를 붙이면 한계 밖 관절은 안쪽으로만, 속도 0.3배로 움직인다.
- 스크립트는 `config/face.yaml`, `robot_limits.yaml`, `robot_ready.yaml`, `camera_calib.yaml` 을 자동으로 읽는다.

### 7단계: 팬·틸트 얼굴 추적 (기본 dry-run)

```bash
.venv/bin/python scripts/step7_track.py                                              # dry-run
.venv/bin/python scripts/step7_track.py --enable-motion --set robot.enable_motion=true   # 실제 구동
.venv/bin/python scripts/step7_track.py --enable-motion --set robot.enable_motion=true --allow-outside-start  # 휴식 자세에서 시작
```

- 제어: 사진을 찍던 순간의 관절 자세 + 그 사진의 머리 각도 오차 = 머리 방향 관절각(절대 목표).
  비전 지연 때문에 같은 오차를 두 번 보정하지 않는다. 알파-베타 필터로 속도를 추정해 0.1초 앞을 목표로 보낸다.
  데드밴드(2.5° 벗어나면 출발, 1° 안이면 정지), 작업 자세 기준 범위 제한(`servo.pan_range_deg`, `tilt_range_deg`),
  추적 속도 상한(`servo.max_pan_dps` 40, `max_tilt_dps` 30). 어깨·팔꿈치는 작업 자세에 고정.
- 상태: INIT → OVERVIEW(대상 없음, 작업 자세) → TRACKING / OCCLUDED → LOST(정지, 8초 뒤 작업 자세 복귀), PAUSED, SAFE_STOP.
- 안전 정지: Space 키, 카메라 0.5초 무응답, 모터 통신 5회 연속 실패, 예외. 해제는 `u` 키만.
- 키: Space 정지, `u` 해제, `t` 일시정지, `h` 대상 해제 + 작업 자세, `a`/`1`~`9`/클릭 선택, `q` 종료(토크 유지).

녹화: `--record` 를 붙이면 실행 폴더에 `raw.mp4`(원본) · `overlay.mp4`(추적 화면) · `crop.mp4`(직캠)를 남긴다.
일부만 원하면 `--record crop` 처럼 쉼표로 지정. 전체 구조와 동작 원리는 [docs/PIPELINE.md](docs/PIPELINE.md).

### 8단계: 평가·튜닝

```bash
.venv/bin/python scripts/step8_evaluate.py --live-only          # runs/*_step7 전부 평가
.venv/bin/python scripts/step7_track.py --no-display --duration 45 --auto-select --switch-every 6 \
    --enable-motion --set robot.enable_motion=true --set servo.pan_range_deg=35   # 재현 가능한 평가 주행
```

- 지표: 모드 비율, 정상 추적 |오차|(대상 전환 직후 1.5초 제외), 대상 전환 계단 응답(수렴 시간·넘침),
  LOST 구간, SAFE_STOP, 움직임 시작 횟수/분, 지연, 모터 루프 주기 밀림. 실행 폴더에 `eval.json`, `eval.png`,
  `runs/eval_<시각>.md` 에 비교 표.
- `--switch-every S`: S초마다 다른 사람으로 대상을 바꿔 빠른 팬을 반복 (재현 가능한 평가).
- `--log-gmc`: 관절 기반 화면 이동과 광류 화면 이동을 `gmc_log.csv` 에 함께 기록 (카메라 지연 추정용).
- 카메라 움직임 보정: 추적기·식별기 위치 예측을 광류 GMC 로 보정하고, 광류가 실패하면 관절 기반 값을 쓴다
  (`servo.ego_motion: fallback | replace | off`).

### 높이 보조 (joint2·3) 와 넓은 팬 범위

- 팬 범위 기본 ±150° (관절 한계 안에서 다시 잘림). 카메라 케이블이 감기지 않는지 확인할 것.
- 피치는 joint2+3+4 합으로 제어하고 joint4 = 목표 피치 − joint2 − joint3 로 풀어 카메라 방향을 유지한다.
- 얼굴을 보느라 카메라가 작업 자세보다 6° 넘게 들리거나 숙여지면 손목(joint4 축)을 수평 거리는 그대로 둔 채
  천천히 올리거나 내린다 (`servo.height`). 카메라가 얼굴 높이에 가까워지면 멈춘다.
- 켜지는 조건: `verify-pitch` 로 세 피치 관절 방향이 실측 확인됨(`config/pitch_verify.yaml`), 그리고 작업 자세에서
  위아래로 옮길 여유가 3cm 이상. 팔을 거의 다 편 작업 자세는 여유가 없어 자동으로 꺼진다 (시작 로그에 표시).

```bash
.venv/bin/python scripts/step6_calibrate.py verify-pitch --enable-motion --set robot.enable_motion=true
```

## 하드웨어 (2026-12-15 스캔)

- OpenManipulator-X: XM430-W350 5개, ID 11~15, 1 Mbps, Protocol 2.0, `/dev/ttyUSB0`. 읽기 전용 스캔은 `scripts/scan_dynamixel.py`
- IRIVER IPC-HD1080: `/dev/video0`, MJPG 1920×1080 최대 30fps, 줌 없음
