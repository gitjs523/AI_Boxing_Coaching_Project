from collections import deque
import math
import os
import subprocess
import sys
import time
import urllib.request

for pkg_name, import_name in [
    ("opencv-python", "cv2"),
    ("numpy", "numpy"),
    ("onnxruntime", "onnxruntime"),
    ("Pillow", "PIL"),
]:
    try:
        __import__(import_name)
    except ImportError:
        print(f"[{pkg_name}] 자동 설치 중...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg_name])

import cv2
import numpy as np
import onnxruntime as ort

from glove_detector import detect_gloves, fuse_wrist
from mitt_game import MittGame
from preprocessing import FramePreprocessor
from report import SessionStats
from ui import CoachUI

# ==========================================
# [1. 모델 로드 & ONNX CPU 스레드 최적화]
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "movenet_singlepose_lightning_4.onnx")
MODEL_URL = (
    "https://huggingface.co/Xenova/movenet-singlepose-lightning/"
    "resolve/main/onnx/model.onnx"
)

if not os.path.exists(MODEL_PATH):
    print("구글 MoveNet(ONNX) 포즈 모델을 다운로드 중입니다...")
    req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as response, open(MODEL_PATH, "wb") as out_file:
        out_file.write(response.read())
    print("모델 다운로드 완료!")


def calculate_angle(a, b, c):
    a, b, c = np.array(a, dtype=np.float32), np.array(b, dtype=np.float32), np.array(c, dtype=np.float32)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(
        a[1] - b[1], a[0] - b[0]
    )
    angle = np.abs(radians * 180.0 / np.pi)
    return 360.0 - angle if angle > 180.0 else float(angle)


def calculate_distance(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def detect_movenet_letterbox(session, input_name, input_type, frame):
    """16:9 비율 왜곡을 막기 위해 192x192 Letterbox 패딩 후 원본 비율로 역변환합니다."""
    h, w, _ = frame.shape
    scale = min(192.0 / w, 192.0 / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)

    canvas = np.zeros((192, 192, 3), dtype=np.uint8)
    dw, dh = (192 - nw) // 2, (192 - nh) // 2
    canvas[dh : dh + nh, dw : dw + nw] = resized

    rgb_img = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    dtype = np.int32 if "int32" in input_type else np.float32
    input_tensor = np.expand_dims(rgb_img.astype(dtype), axis=0)

    raw_kpts = session.run(None, {input_name: input_tensor})[0][0, 0]

    real_kpts = np.zeros_like(raw_kpts)
    py = raw_kpts[:, 0] * 192.0
    px = raw_kpts[:, 1] * 192.0
    real_kpts[:, 0] = (py - dh) / nh
    real_kpts[:, 1] = (px - dw) / nw
    real_kpts[:, 2] = raw_kpts[:, 2]
    return real_kpts


sess_options = ort.SessionOptions()
sess_options.intra_op_num_threads = 2
sess_options.inter_op_num_threads = 1
session = ort.InferenceSession(
    MODEL_PATH, sess_options=sess_options, providers=["CPUExecutionProvider"]
)

input_info = session.get_inputs()[0]
input_name, input_type = input_info.name, input_info.type

# ==========================================
# [2. 웹캠 연결 (DSHOW 우선 탐색)]
# ==========================================
cap = None
for idx in [0, 1, 2]:
    temp_cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    if temp_cap.isOpened():
        ret, test_frame = temp_cap.read()
        if ret and test_frame is not None and test_frame.size > 0:
            cap = temp_cap
            break
        temp_cap.release()

if cap is None:
    for idx in [0, 1, 2]:
        temp_cap = cv2.VideoCapture(idx)
        if temp_cap.isOpened():
            ret, test_frame = temp_cap.read()
            if ret and test_frame is not None and test_frame.size > 0:
                cap = temp_cap
                break
            temp_cap.release()

if cap is None or not cap.isOpened():
    print("\n[카메라 연결 실패] 웹캠 프레임을 읽어올 수 없습니다.")
    sys.exit()

# CPU 부하를 더 줄이려면 1280x720 대신 640x480 권장
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# ==========================================
# [3. 모듈 및 상태 변수 초기화]
# ==========================================
ui = CoachUI()
preprocessor = FramePreprocessor()
game = MittGame()
stats = SessionStats(version="integrated-v1")

clahe_mode = 0       # 0: 꺼짐, 1: 켜짐, 2: 자동
clahe_active = False
hsv_enabled = False

jab_count, cross_count, duck_count = 0, 0, 0
jab_state, cross_state, duck_state = "GUARD", "GUARD", "STAND"
jab_start_time, cross_start_time, last_punch_speed = 0.0, 0.0, 0.0
base_torso_height = 0.0

feedback_msg = "상체가 보이도록 조금만 뒤로 물러서 주세요!"
feedback_color = (0, 255, 0)

prev_kpts = None
last_valid_kpts = None
missing_frames = 0
MAX_MISSING_FRAMES = 5

FILTER_MODES = ["ADAPTIVE", "FIXED", "OFF"]
filter_mode_idx = 0
ALPHA_MIN = 0.22
ALPHA_MAX = 0.92

left_wrist_trail = deque(maxlen=14)
right_wrist_trail = deque(maxlen=14)
prev_l_wrist, prev_r_wrist = None, None

prev_loop_start = None
fps_ema = 30.0
infer_ms = 0.0


def reset_session_state():
    global jab_count, cross_count, duck_count
    global jab_state, cross_state, duck_state
    global jab_start_time, cross_start_time, last_punch_speed, base_torso_height
    global feedback_msg, feedback_color, prev_l_wrist, prev_r_wrist
    global game, stats

    jab_count, cross_count, duck_count = 0, 0, 0
    jab_state, cross_state, duck_state = "GUARD", "GUARD", "STAND"
    jab_start_time, cross_start_time, last_punch_speed = 0.0, 0.0, 0.0
    base_torso_height = 0.0
    prev_l_wrist, prev_r_wrist = None, None
    left_wrist_trail.clear()
    right_wrist_trail.clear()
    game = MittGame()
    stats = SessionStats(version="integrated-v1")
    feedback_msg = "기록이 초기화되었습니다! 가드를 유지하세요."
    feedback_color = (0, 255, 0)


try:
    while cap.isOpened():
        loop_start = time.perf_counter()
        if prev_loop_start is not None:
            dt = max(loop_start - prev_loop_start, 1e-6)
            fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt)
        prev_loop_start = loop_start

        ret, frame = cap.read()
        if not ret or frame is None or frame.size == 0:
            continue

        stats.frames += 1

        # CLAHE 전처리 (필요할 때만 수행)
        if clahe_mode == 2:
            gray_small = cv2.cvtColor(cv2.resize(frame, (80, 60)), cv2.COLOR_BGR2GRAY)
            clahe_active = float(gray_small.mean()) < (95.0 if clahe_active else 75.0)
        else:
            clahe_active = clahe_mode == 1

        preprocessor.enabled = clahe_active
        if clahe_active:
            stats.clahe_frames += 1
            frame = preprocessor.apply(frame)

        # Letterbox MoveNet 추론
        infer_start = time.perf_counter()
        raw_kpts = detect_movenet_letterbox(session, input_name, input_type, frame)
        infer_ms = (time.perf_counter() - infer_start) * 1000.0
        stats.infer_total += infer_ms

        # 적응형 EMA 필터
        kpts = raw_kpts.copy()
        current_mode = FILTER_MODES[filter_mode_idx]
        if prev_kpts is not None and current_mode != "OFF":
            raw_pos = raw_kpts[:, :2]
            conf = raw_kpts[:, 2]

            if current_mode == "FIXED":
                kpts[:, :2] = 0.35 * raw_pos + 0.65 * prev_kpts[:, :2]
            else:
                dist = np.linalg.norm(raw_pos - prev_kpts[:, :2], axis=1)
                dynamic_alpha = np.clip(
                    ALPHA_MIN + (dist - 0.004) * ((ALPHA_MAX - ALPHA_MIN) / 0.021),
                    ALPHA_MIN,
                    ALPHA_MAX,
                )
                is_moving = dist >= 0.012
                rest_conf_weight = np.clip((conf - 0.20) / 0.45, 0.45, 1.0)
                effective_alpha = np.where(
                    is_moving, dynamic_alpha, dynamic_alpha * rest_conf_weight
                )
                is_false_jump = (dist > 0.28) & (conf < 0.35)
                effective_alpha = np.where(is_false_jump, 0.10, effective_alpha)
                kpts[:, :2] = (
                    effective_alpha[:, None] * raw_pos
                    + (1.0 - effective_alpha[:, None]) * prev_kpts[:, :2]
                )

        prev_kpts = kpts.copy()

        display_frame = cv2.flip(frame, 1)
        h, w, _ = display_frame.shape

        core_visible = kpts[0][2] > 0.30 and (kpts[5][2] > 0.20 or kpts[6][2] > 0.20)
        limbs_visible = all(kpts[i][2] > 0.08 for i in [7, 8, 9, 10])
        is_detected = core_visible and limbs_visible

        if is_detected:
            missing_frames = 0
            last_valid_kpts = kpts.copy()
            active_kpts = kpts
        elif core_visible:
            missing_frames = 0
            if last_valid_kpts is not None:
                blended = kpts.copy()
                for idx in [7, 8, 9, 10]:
                    if kpts[idx][2] <= 0.08:
                        blended[idx] = last_valid_kpts[idx]
                last_valid_kpts = blended.copy()
                active_kpts = blended
                is_detected = True
            else:
                last_valid_kpts = kpts.copy()
                active_kpts = kpts
                is_detected = True
        else:
            missing_frames += 1
            active_kpts = (
                last_valid_kpts if missing_frames <= MAX_MISSING_FRAMES else None
            )

        hands = {"left": None, "right": None}
        angles = {}
        shoulder_width = 0.0
        valid_pose = False

        if active_kpts is not None:
            def get_mirror_pt(idx):
                y, x, _ = active_kpts[idx]
                return [int((1.0 - x) * w), int(y * h)]

            nose = get_mirror_pt(0)
            l_shoulder, r_shoulder = get_mirror_pt(5), get_mirror_pt(6)
            l_elbow, r_elbow = get_mirror_pt(7), get_mirror_pt(8)
            l_wrist, r_wrist = get_mirror_pt(9), get_mirror_pt(10)

            shoulder_width = calculate_distance(l_shoulder, r_shoulder)
            shoulder_center = [
                int((l_shoulder[0] + r_shoulder[0]) / 2),
                int((l_shoulder[1] + r_shoulder[1]) / 2),
            ]
            torso_height = shoulder_center[1] - nose[1]

            left_arm_angle = calculate_angle(l_shoulder, l_elbow, l_wrist)
            right_arm_angle = calculate_angle(r_shoulder, r_elbow, r_wrist)
            l_arm_color = (255, 255, 0)
            r_arm_color = (0, 255, 0)

            if torso_height < 25 and base_torso_height == 0.0:
                feedback_msg = "가까워요! 양쪽 어깨가 보이게 뒤로 물러서세요."
                feedback_color = (0, 165, 255)
            else:
                if is_detected and duck_state == "STAND" and torso_height > 35:
                    if base_torso_height == 0.0:
                        base_torso_height = float(torso_height)
                    else:
                        base_torso_height = (
                            0.95 * base_torso_height + 0.05 * torso_height
                        )

                ref_height = max(base_torso_height, float(torso_height), 40.0)
                r_guard_dist = calculate_distance(r_wrist, nose) / ref_height
                l_guard_dist = calculate_distance(l_wrist, nose) / ref_height
                l_reach_ratio = calculate_distance(l_shoulder, l_wrist) / ref_height
                r_reach_ratio = calculate_distance(r_shoulder, r_wrist) / ref_height

                l_velocity = (
                    calculate_distance(l_wrist, prev_l_wrist) / ref_height
                    if prev_l_wrist is not None
                    else 0.0
                )
                r_velocity = (
                    calculate_distance(r_wrist, prev_r_wrist) / ref_height
                    if prev_r_wrist is not None
                    else 0.0
                )

                is_r_hand_low = r_wrist[1] > r_shoulder[1]
                is_l_hand_low = l_wrist[1] > l_shoulder[1]
                now = time.time()

                if is_detected:
                    valid_pose = True
                    stats.detected_frames += 1
                    angles = {"left": left_arm_angle, "right": right_arm_angle}

                    fused_l = list(l_wrist)
                    fused_r = list(r_wrist)
                    if hsv_enabled:
                        gloves = detect_gloves(
                            display_frame, l_wrist, r_wrist, shoulder_width
                        )
                        if gloves["left"] is not None:
                            stats.hsv_left_frames += 1
                            fused_l = list(
                                fuse_wrist(l_wrist, gloves["left"], max(shoulder_width, 40.0))
                            )
                        if gloves["right"] is not None:
                            stats.hsv_right_frames += 1
                            fused_r = list(
                                fuse_wrist(r_wrist, gloves["right"], max(shoulder_width, 40.0))
                            )

                    hands = {"left": fused_l, "right": fused_r}
                    prev_l_wrist, prev_r_wrist = l_wrist.copy(), r_wrist.copy()

                    l_norm_speed = 0.0
                    if left_wrist_trail:
                        dist_l = calculate_distance(
                            (left_wrist_trail[-1][0], left_wrist_trail[-1][1]), l_wrist
                        )
                        if dist_l > w * 0.30:
                            left_wrist_trail.clear()
                        else:
                            l_norm_speed = dist_l / ref_height

                    r_norm_speed = 0.0
                    if right_wrist_trail:
                        dist_r = calculate_distance(
                            (right_wrist_trail[-1][0], right_wrist_trail[-1][1]), r_wrist
                        )
                        if dist_r > w * 0.30:
                            right_wrist_trail.clear()
                        else:
                            r_norm_speed = dist_r / ref_height

                    left_wrist_trail.append((l_wrist[0], l_wrist[1], l_norm_speed))
                    right_wrist_trail.append((r_wrist[0], r_wrist[1], r_norm_speed))

                    # 1. 연속 더킹/위빙
                    duck_ratio = torso_height / max(base_torso_height, 40.0)
                    if duck_ratio < 0.68:
                        if duck_state == "STAND":
                            duck_count += 1
                            duck_state = "DUCKED"
                        feedback_msg = "더킹 / 위빙 동작 감지!"
                        feedback_color = (255, 255, 0)
                    elif duck_ratio > 0.82 and duck_state == "DUCKED":
                        duck_state = "STAND"

                    # 가드 품질 집계
                    guard_bad = r_guard_dist > 1.8 or is_r_hand_low
                    if guard_bad:
                        stats.warnings += 1
                    if left_arm_angle < 95 and right_arm_angle < 110:
                        stats.guard_samples += 1
                        if (
                            not guard_bad
                            and not is_l_hand_low
                            and l_guard_dist <= 1.8
                        ):
                            stats.good_guard += 1

                    # 2. 왼손 잽(Jab)
                    if (left_arm_angle > 90 or l_velocity > 0.35) and jab_state == "GUARD":
                        if jab_start_time == 0.0 or (now - jab_start_time > 0.8):
                            jab_start_time = now

                    is_left_extended = (
                        (left_arm_angle > 125)
                        or (left_arm_angle > 110 and l_reach_ratio > 1.65)
                        or (
                            l_velocity > 0.55
                            and left_arm_angle > 105
                            and l_reach_ratio > 1.45
                        )
                    )

                    if is_left_extended:
                        if jab_state == "GUARD":
                            jab_count += 1
                            jab_state = "EXTENDED"
                            if not guard_bad:
                                stats.good_jabs += 1
                            if jab_start_time > 0:
                                last_punch_speed = round(
                                    max(0.04, min(0.80, now - jab_start_time)), 2
                                )
                                jab_start_time = 0.0

                        if guard_bad:
                            feedback_msg = "경고: 오른손 가드를 올리세요!"
                            feedback_color, r_arm_color = (0, 0, 255), (0, 0, 255)
                        else:
                            feedback_msg = f"좋은 잽! ({last_punch_speed:.2f}초)"
                            feedback_color = (0, 255, 0)
                    elif left_arm_angle < 115 and l_reach_ratio < 1.55:
                        jab_state, jab_start_time = "GUARD", 0.0

                    # 3. 오른손 스트레이트(Cross)
                    if (
                        right_arm_angle > 90 or r_velocity > 0.35
                    ) and cross_state == "GUARD":
                        if cross_start_time == 0.0 or (now - cross_start_time > 0.8):
                            cross_start_time = now

                    is_right_extended = (
                        (right_arm_angle > 125)
                        or (right_arm_angle > 110 and r_reach_ratio > 1.65)
                        or (
                            r_velocity > 0.55
                            and right_arm_angle > 105
                            and r_reach_ratio > 1.45
                        )
                    )

                    if is_right_extended:
                        if cross_state == "GUARD":
                            cross_count += 1
                            cross_state = "EXTENDED"
                            if jab_start_time > 0 and now - jab_start_time > 0.8:
                                jab_start_time = 0.0
                            if cross_start_time > 0:
                                last_punch_speed = round(
                                    max(0.04, min(0.80, now - cross_start_time)), 2
                                )
                                cross_start_time = 0.0

                        if l_guard_dist > 1.8 or is_l_hand_low:
                            feedback_msg = "경고: 왼손 가드를 올리세요!"
                            feedback_color, l_arm_color = (0, 0, 255), (0, 0, 255)
                        else:
                            feedback_msg = f"좋은 스트레이트! ({last_punch_speed:.2f}초)"
                            feedback_color = (0, 255, 0)
                    elif right_arm_angle < 115 and r_reach_ratio < 1.55:
                        cross_state, cross_start_time = "GUARD", 0.0

                    # 4. 평상시 스탠스 체크
                    if (
                        jab_state == "GUARD"
                        and cross_state == "GUARD"
                        and duck_state == "STAND"
                    ):
                        if is_l_hand_low or is_r_hand_low:
                            feedback_msg = "가드를 올려 턱을 보호하세요!"
                            feedback_color = (0, 165, 255)
                        elif "경고" in feedback_msg or "가드를" in feedback_msg:
                            feedback_msg = "자세 양호! 준비 완료."
                            feedback_color = (0, 255, 0)

            # 궤적 및 스켈레톤 그리기
            for i in range(1, len(left_wrist_trail)):
                ratio = i / float(len(left_wrist_trail))
                speed_boost = min(1.0, left_wrist_trail[i][2] / 0.35)
                thickness = max(1, int(ratio * (4 + 6 * speed_boost)))
                cv2.line(
                    display_frame,
                    (left_wrist_trail[i - 1][0], left_wrist_trail[i - 1][1]),
                    (left_wrist_trail[i][0], left_wrist_trail[i][1]),
                    (
                        int((220 - 120 * speed_boost) * ratio),
                        int((200 + 55 * speed_boost) * ratio),
                        int(255 * speed_boost * ratio),
                    ),
                    thickness,
                    cv2.LINE_AA,
                )

            for i in range(1, len(right_wrist_trail)):
                ratio = i / float(len(right_wrist_trail))
                speed_boost = min(1.0, right_wrist_trail[i][2] / 0.35)
                thickness = max(1, int(ratio * (4 + 6 * speed_boost)))
                cv2.line(
                    display_frame,
                    (right_wrist_trail[i - 1][0], right_wrist_trail[i - 1][1]),
                    (right_wrist_trail[i][0], right_wrist_trail[i][1]),
                    (
                        int(40 * speed_boost * ratio),
                        int((150 - 60 * speed_boost) * ratio),
                        int((200 + 55 * speed_boost) * ratio),
                    ),
                    thickness,
                    cv2.LINE_AA,
                )

            cv2.line(display_frame, nose, shoulder_center, (255, 0, 255), 3, cv2.LINE_AA)
            cv2.line(display_frame, l_shoulder, r_shoulder, (255, 0, 255), 3, cv2.LINE_AA)
            cv2.line(display_frame, l_shoulder, l_elbow, l_arm_color, 4, cv2.LINE_AA)
            cv2.line(display_frame, l_elbow, l_wrist, l_arm_color, 4, cv2.LINE_AA)
            cv2.line(display_frame, r_shoulder, r_elbow, r_arm_color, 4, cv2.LINE_AA)
            cv2.line(display_frame, r_elbow, r_wrist, r_arm_color, 4, cv2.LINE_AA)

            for pt in [nose, l_shoulder, r_shoulder, l_elbow, r_elbow]:
                cv2.circle(display_frame, pt, 6, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(display_frame, l_wrist, 12, (255, 200, 0), -1, cv2.LINE_AA)
            cv2.circle(display_frame, r_wrist, 12, (0, 140, 255), -1, cv2.LINE_AA)
        else:
            left_wrist_trail.clear()
            right_wrist_trail.clear()
            prev_l_wrist, prev_r_wrist = None, None
            if missing_frames > 15:
                prev_kpts = None

        # 미트 게임 & 통계 동기화 & UI 렌더링
        if not valid_pose and missing_frames > MAX_MISSING_FRAMES:
            jab_state, cross_state = "GUARD", "GUARD"

        game.update(
            display_frame.shape,
            hands,
            angles,
            shoulder_width,
            timestamp=time.monotonic(),
        )
        game.draw(display_frame)

        stats.jab_count = jab_count + cross_count
        stats.sync_game(game)

        screen = ui.render(
            display_frame,
            stats,
            game,
            feedback_msg,
            valid_pose,
            clahe_mode,
            clahe_active,
            hsv_enabled,
            current_mode,
            fps_ema,
            infer_ms,
        )
        ui.present(screen)

        elapsed_ms = (time.perf_counter() - loop_start) * 1000.0
        wait_ms = max(1, int(33 - elapsed_ms))
        key = cv2.waitKey(wait_ms) & 0xFF

        try:
            if cv2.getWindowProperty(ui.window, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break

        if key in (ord("?"), ord("/")):
            ui.help = not ui.help
        elif key == ord("q"):
            break
        elif key == ord("c"):
            clahe_mode = (clahe_mode + 1) % 3
        elif key == ord("g"):
            game.toggle()
        elif key == ord("h"):
            hsv_enabled = not hsv_enabled
        elif key == ord("f"):
            filter_mode_idx = (filter_mode_idx + 1) % len(FILTER_MODES)
            prev_kpts = None
        elif key == ord("p"):
            saved = stats.save(os.path.join(SCRIPT_DIR, "reports"))
            print("리포트 저장:", saved)
        elif key == ord("r"):
            reset_session_state()
        elif key == ord("s"):
            save_path = os.path.join(SCRIPT_DIR, "screenshot_latest.png")
            is_ok, buf = cv2.imencode(".png", screen)
            if is_ok:
                buf.tofile(save_path)
                print(f"스크린샷 저장 완료: {save_path}")

except KeyboardInterrupt:
    pass
finally:
    cap.release()
    try:
        paths = stats.save(os.path.join(SCRIPT_DIR, "reports"))
        print("최종 리포트 저장:", paths)
        if cv2.getWindowProperty(ui.window, cv2.WND_PROP_VISIBLE) >= 1:
            ui.summary(stats, paths)
            cv2.waitKey(0)
    except Exception as e:
        print("종료 처리 중 안내:", e)
    cv2.destroyAllWindows()