import os
import sys

MODULE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "ai boxing coach"
)
if os.path.isdir(MODULE_DIR) and MODULE_DIR not in sys.path:
    sys.path.insert(0, MODULE_DIR)

from collections import deque
import math
import subprocess
import threading
import time
import urllib.request

for pkg_name, import_name in [
    ("opencv-python", "cv2"),
    ("numpy", "numpy"),
    ("onnxruntime", "onnxruntime"),
    ("flask", "flask"),
]:
    try:
        __import__(import_name)
    except ImportError:
        print(f"[{pkg_name}] 자동 설치 중...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg_name])

import cv2
from flask import Flask, Response, jsonify, render_template, request
import numpy as np
import onnxruntime as ort

from glove_detector import detect_gloves, fuse_wrist
from mitt_game import DIFFICULTY_ORDER, MittGame
from preprocessing import FramePreprocessor
from report import SessionStats

app = Flask(__name__)

# ==========================================
# [1. MoveNet ONNX 모델 로드]
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(SCRIPT_DIR, "movenet_singlepose_lightning_4.onnx")
MODEL_URL = (
    "https://huggingface.co/Xenova/movenet-singlepose-lightning/"
    "resolve/main/onnx/model.onnx"
)

if not os.path.exists(MODEL_PATH):
    print("MoveNet 모델 다운로드 중...")
    req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as response, open(MODEL_PATH, "wb") as out_file:
        out_file.write(response.read())
    print("모델 다운로드 완료!")

sess_options = ort.SessionOptions()
sess_options.intra_op_num_threads = 2
sess_options.inter_op_num_threads = 1
session = ort.InferenceSession(
    MODEL_PATH, sess_options=sess_options, providers=["CPUExecutionProvider"]
)
input_info = session.get_inputs()[0]
input_name, input_type = input_info.name, input_info.type


def calculate_angle(a, b, c):
    a = np.array(a, dtype=np.float32)
    b = np.array(b, dtype=np.float32)
    c = np.array(c, dtype=np.float32)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(
        a[1] - b[1], a[0] - b[0]
    )
    angle = np.abs(radians * 180.0 / np.pi)
    return 360.0 - angle if angle > 180.0 else float(angle)


def calculate_distance(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def detect_movenet_letterbox(frame):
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
    real_kpts[:, 0] = (raw_kpts[:, 0] * 192.0 - dh) / nh
    real_kpts[:, 1] = (raw_kpts[:, 1] * 192.0 - dw) / nw
    real_kpts[:, 2] = raw_kpts[:, 2]
    return real_kpts


# ==========================================
# [2. 공유 상태 및 제어 플래그]
# ==========================================
state_lock = threading.Lock()
reset_requested = False
game_start_requested = False
game_stop_requested = False
report_save_requested = False

FILTER_MODES = ["ADAPTIVE", "FIXED", "OFF"]
CLAHE_LABELS = ["꺼짐", "켜짐", "자동"]

web_state = {
    "jab_count": 0,
    "cross_count": 0,
    "last_speed": 0.0,
    "accuracy": 100.0,
    "guard_rate": 0.0,
    "posture_score": None,
    "grade": "미평가",
    "score": 0,
    "combo": 0,
    "max_combo": 0,
    "hits": 0,
    "misses": 0,
    "game_accuracy": 0.0,
    "remaining": 60.0,
    "game_active": False,
    "game_difficulty": "NORMAL",
    "mode": "practice",
    "camera_active": False,
    "clahe_mode": 0,
    "clahe_label": "꺼짐",
    "clahe_active": False,
    "hsv_enabled": False,
    "filter_mode": "ADAPTIVE",
    "fps": 0.0,
    "infer_ms": 0.0,
    "feedback": "카메라 켜기 버튼을 눌러 시작하세요.",
    "status_color": "#d5ff45",
    "last_report": "",
}


def make_idle_frame(message="CAMERA OFF"):
    img = np.full((480, 640, 3), (11, 14, 19), dtype=np.uint8)
    (tw, _), _ = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    tx = max(20, (640 - tw) // 2)
    cv2.putText(
        img,
        message,
        (tx, 245),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (135, 146, 162),
        2,
        cv2.LINE_AA,
    )
    return img


def encode_jpeg(frame, quality=75):
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else b""


frame_cond = threading.Condition()
latest_jpeg = encode_jpeg(make_idle_frame("CAMERA OFF"))
frame_seq = 0
worker_started = False
worker_lock = threading.Lock()


def publish_frame(jpeg_bytes):
    global latest_jpeg, frame_seq
    if not jpeg_bytes:
        return
    with frame_cond:
        latest_jpeg = jpeg_bytes
        frame_seq += 1
        frame_cond.notify_all()


def open_webcam():
    candidates = [
        (1, cv2.CAP_ANY),
        (2, cv2.CAP_ANY),
        (0, cv2.CAP_ANY),
        (1, cv2.CAP_DSHOW),
        (2, cv2.CAP_DSHOW),
        (0, cv2.CAP_DSHOW),
    ]
    for idx, backend in candidates:
        temp = None
        try:
            temp = cv2.VideoCapture(idx, backend)
            if not temp.isOpened():
                if temp is not None:
                    temp.release()
                continue
            try:
                temp.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                temp.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                temp.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                temp.set(cv2.CAP_PROP_FPS, 30)
                temp.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:
                pass

            for _ in range(5):
                ret, test_frame = temp.read()
                if ret and test_frame is not None and test_frame.size > 0:
                    actual_fps = temp.get(cv2.CAP_PROP_FPS)
                    print(
                        f"[웹캠 연결 성공] 인덱스: {idx}, 백엔드: {backend}, 설정 FPS: {actual_fps}"
                    )
                    return temp
                time.sleep(0.03)
            temp.release()
        except Exception:
            if temp is not None:
                try:
                    temp.release()
                except Exception:
                    pass
    return None


# ==========================================
# [3. 백그라운드 실시간 분석 워커]
# ==========================================
def camera_worker():
    global reset_requested, game_start_requested, game_stop_requested, report_save_requested

    cap = None
    preprocessor = FramePreprocessor()
    mitt_game = MittGame(difficulty="NORMAL")
    stats = SessionStats(version="web-integrated-v5")

    clahe_active = False
    jab_count, cross_count = 0, 0
    jab_state, cross_state = "GUARD", "GUARD"
    jab_start_time, cross_start_time, last_punch_speed = 0.0, 0.0, 0.0

    prev_kpts = None
    last_valid_kpts = None
    missing_frames = 0
    MAX_MISSING_FRAMES = 6
    ALPHA_MIN, ALPHA_MAX = 0.16, 0.95
    LIMB_CONF_MIN = 0.20

    tracked_anchor = None
    anchor_lost_frames = 0

    left_wrist_trail = deque(maxlen=10)
    right_wrist_trail = deque(maxlen=10)
    prev_l_wrist, prev_r_wrist = None, None

    prev_loop_start = None
    fps_ema = 30.0
    infer_ms = 0.0

    idle_off_jpeg = encode_jpeg(make_idle_frame("CAMERA OFF"))
    idle_err_jpeg = encode_jpeg(make_idle_frame("WEBCAM NOT FOUND"))

    def reset_local_state():
        nonlocal jab_count, cross_count
        nonlocal jab_state, cross_state
        nonlocal jab_start_time, cross_start_time, last_punch_speed
        nonlocal prev_kpts, last_valid_kpts, missing_frames, prev_l_wrist, prev_r_wrist
        nonlocal tracked_anchor, anchor_lost_frames
        nonlocal mitt_game, stats

        jab_count, cross_count = 0, 0
        jab_state, cross_state = "GUARD", "GUARD"
        jab_start_time, cross_start_time, last_punch_speed = 0.0, 0.0, 0.0
        prev_kpts = None
        last_valid_kpts = None
        missing_frames = 0
        tracked_anchor = None
        anchor_lost_frames = 0
        prev_l_wrist, prev_r_wrist = None, None
        left_wrist_trail.clear()
        right_wrist_trail.clear()
        mitt_game = MittGame(difficulty=mitt_game.difficulty)
        stats = SessionStats(version="web-integrated-v5")

    while True:
        loop_start = time.perf_counter()
        if prev_loop_start is not None:
            dt = max(loop_start - prev_loop_start, 1e-6)
            fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt)
        prev_loop_start = loop_start

        with state_lock:
            cam_on = web_state["camera_active"]
            current_mode = web_state["mode"]
            clahe_mode = web_state["clahe_mode"]
            hsv_on = web_state["hsv_enabled"]
            filter_mode = web_state["filter_mode"]
            desired_diff = web_state["game_difficulty"]

            if mitt_game.difficulty != desired_diff:
                mitt_game.set_difficulty(desired_diff)

            if reset_requested:
                reset_local_state()
                reset_requested = False
            if game_start_requested:
                web_state["mode"] = "game"
                current_mode = "game"
                if mitt_game.enabled:
                    mitt_game.enabled = False
                mitt_game.set_difficulty(desired_diff)
                mitt_game.toggle()
                game_start_requested = False
            if game_stop_requested:
                if mitt_game.enabled:
                    mitt_game.toggle()
                game_stop_requested = False
            if report_save_requested:
                stats.jab_count = jab_count + cross_count
                stats.sync_game(mitt_game)
                saved_paths = stats.save(os.path.join(SCRIPT_DIR, "reports"))
                web_state["last_report"] = str(saved_paths[0].name)
                report_save_requested = False

        if not cam_on:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
                cap = None
            tracked_anchor = None
            prev_kpts = None
            publish_frame(idle_off_jpeg)
            time.sleep(0.08)
            continue

        if cap is None or not cap.isOpened():
            cap = open_webcam()
            if cap is None:
                with state_lock:
                    web_state["feedback"] = "웹캠 연결 실패: USB 연결 또는 카메라 권한을 확인하세요."
                    web_state["status_color"] = "#ff5b52"
                    web_state["fps"] = 0.0
                publish_frame(idle_err_jpeg)
                time.sleep(0.6)
                continue
            else:
                with state_lock:
                    web_state["feedback"] = "카메라가 연결되었습니다."
                    web_state["status_color"] = "#d5ff45"

        try:
            ret, frame = cap.read()
            if not ret or frame is None or frame.size == 0:
                time.sleep(0.015)
                continue

            stats.frames += 1

            if clahe_mode == 2:
                small_gray = cv2.cvtColor(
                    cv2.resize(frame, (80, 60)), cv2.COLOR_BGR2GRAY
                )
                clahe_active = float(small_gray.mean()) < (
                    95.0 if clahe_active else 75.0
                )
            else:
                clahe_active = clahe_mode == 1

            preprocessor.enabled = clahe_active
            if clahe_active:
                stats.clahe_frames += 1
                frame = preprocessor.apply(frame)

            infer_t0 = time.perf_counter()
            raw_kpts = detect_movenet_letterbox(frame)
            infer_ms = (time.perf_counter() - infer_t0) * 1000.0
            stats.infer_total += infer_ms

            # 1) 다중 인물 전환 방지: 주 사용자 상체 앵커 확인
            raw_core_ok = raw_kpts[0][2] > 0.35 and (
                raw_kpts[5][2] > 0.25 or raw_kpts[6][2] > 0.25
            )
            subject_locked_ok = False
            if raw_core_ok:
                if raw_kpts[5][2] > 0.25 and raw_kpts[6][2] > 0.25:
                    cx = float((raw_kpts[5][1] + raw_kpts[6][1]) * 0.5)
                    cy = float(
                        (raw_kpts[0][0] + (raw_kpts[5][0] + raw_kpts[6][0]) * 0.5) * 0.5
                    )
                else:
                    cx, cy = float(raw_kpts[0][1]), float(raw_kpts[0][0])

                if tracked_anchor is None:
                    tracked_anchor = (cx, cy)
                    anchor_lost_frames = 0
                    subject_locked_ok = True
                else:
                    anchor_dist = math.hypot(
                        cx - tracked_anchor[0], cy - tracked_anchor[1]
                    )
                    if anchor_dist > 0.28 and anchor_lost_frames < 18:
                        anchor_lost_frames += 1
                        subject_locked_ok = False
                    else:
                        tracked_anchor = (
                            0.85 * tracked_anchor[0] + 0.15 * cx,
                            0.85 * tracked_anchor[1] + 0.15 * cy,
                        )
                        anchor_lost_frames = 0
                        subject_locked_ok = True

            # 2) 무지연 적응형 EMA 필터 (뻗기/회수 모션 블러 지연 제거 + 정지 시 팔꿈치 단독 떨림 억제)
            kpts = raw_kpts.copy()
            if prev_kpts is not None and filter_mode != "OFF" and subject_locked_ok:
                raw_pos = raw_kpts[:, :2]
                conf = raw_kpts[:, 2]
                if filter_mode == "FIXED":
                    kpts[:, :2] = 0.35 * raw_pos + 0.65 * prev_kpts[:, :2]
                else:
                    dist = np.linalg.norm(raw_pos - prev_kpts[:, :2], axis=1)
                    dynamic_alpha = np.clip(
                        ALPHA_MIN
                        + (dist - 0.006) * ((ALPHA_MAX - ALPHA_MIN) / 0.018),
                        ALPHA_MIN,
                        ALPHA_MAX,
                    )

                    is_moving = (dist >= 0.014) & (conf >= 0.12)
                    static_alpha = np.where(
                        dist < 0.007,
                        0.05,
                        ALPHA_MIN * np.clip(conf / 0.40, 0.25, 1.0),
                    )
                    effective_alpha = np.where(is_moving, dynamic_alpha, static_alpha)

                    if dist[5] < 0.012 and dist[9] < 0.012 and dist[7] < 0.055:
                        effective_alpha[7] = 0.06
                    if dist[6] < 0.012 and dist[10] < 0.012 and dist[8] < 0.055:
                        effective_alpha[8] = 0.06

                    is_false_jump = (dist > 0.30) & (conf < 0.25)
                    effective_alpha = np.where(is_false_jump, 0.05, effective_alpha)

                    kpts[:, :2] = (
                        effective_alpha[:, None] * raw_pos
                        + (1.0 - effective_alpha[:, None]) * prev_kpts[:, :2]
                    )

            if subject_locked_ok:
                prev_kpts = kpts.copy()

            display_frame = cv2.flip(frame, 1)
            h, w, _ = display_frame.shape

            core_visible = subject_locked_ok
            limbs_visible = all(kpts[i][2] > LIMB_CONF_MIN for i in [7, 8, 9, 10])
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
                        if kpts[idx][2] <= LIMB_CONF_MIN:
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
                    last_valid_kpts
                    if missing_frames <= MAX_MISSING_FRAMES
                    else None
                )

            hands = {"left": None, "right": None}
            angles = {}
            shoulder_width = 0.0
            fb_text = "자세를 유지하세요."
            fb_hex = "#d5ff45"
            now_mono = time.monotonic()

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

                fused_l = list(l_wrist)
                fused_r = list(r_wrist)
                if hsv_on:
                    gloves = detect_gloves(
                        display_frame, l_wrist, r_wrist, shoulder_width
                    )
                    if gloves["left"] is not None:
                        stats.hsv_left_frames += 1
                        fused_l = list(
                            fuse_wrist(
                                l_wrist,
                                gloves["left"],
                                max(shoulder_width, 40.0),
                            )
                        )
                    if gloves["right"] is not None:
                        stats.hsv_right_frames += 1
                        fused_r = list(
                            fuse_wrist(
                                r_wrist,
                                gloves["right"],
                                max(shoulder_width, 40.0),
                            )
                        )

                hands = {"left": fused_l, "right": fused_r}
                angles = {"left": left_arm_angle, "right": right_arm_angle}

                if torso_height < 25:
                    fb_text = "양쪽 어깨가 보이게 조금 뒤로 물러서세요."
                    fb_hex = "#f59e0b"
                else:
                    ref_height = max(float(torso_height), 40.0)
                    r_guard_dist = calculate_distance(r_wrist, nose) / ref_height
                    l_guard_dist = calculate_distance(l_wrist, nose) / ref_height
                    l_reach_ratio = (
                        calculate_distance(l_shoulder, l_wrist) / ref_height
                    )
                    r_reach_ratio = (
                        calculate_distance(r_shoulder, r_wrist) / ref_height
                    )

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
                    now_wall = time.time()

                    if is_detected:
                        stats.detected_frames += 1
                        prev_l_wrist, prev_r_wrist = l_wrist.copy(), r_wrist.copy()

                        l_norm_speed = 0.0
                        if left_wrist_trail:
                            dist_l = calculate_distance(
                                (left_wrist_trail[-1][0], left_wrist_trail[-1][1]),
                                l_wrist,
                            )
                            if dist_l > w * 0.25:
                                left_wrist_trail.clear()
                            else:
                                l_norm_speed = dist_l / ref_height

                        r_norm_speed = 0.0
                        if right_wrist_trail:
                            dist_r = calculate_distance(
                                (right_wrist_trail[-1][0], right_wrist_trail[-1][1]),
                                r_wrist,
                            )
                            if dist_r > w * 0.25:
                                right_wrist_trail.clear()
                            else:
                                r_norm_speed = dist_r / ref_height

                        left_wrist_trail.append((l_wrist[0], l_wrist[1], l_norm_speed))
                        right_wrist_trail.append(
                            (r_wrist[0], r_wrist[1], r_norm_speed)
                        )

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

                        # 1. 왼손 잽
                        if (
                            left_arm_angle > 90 or l_velocity > 0.35
                        ) and jab_state == "GUARD":
                            if jab_start_time == 0.0 or (
                                now_wall - jab_start_time > 0.8
                            ):
                                jab_start_time = now_wall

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
                                        max(0.04, min(0.80, now_wall - jab_start_time)),
                                        2,
                                    )
                                    jab_start_time = 0.0

                            if guard_bad:
                                fb_text = "경고: 잽을 칠 때 오른손 가드를 올리세요."
                                fb_hex = "#ff5b52"
                                r_arm_color = (0, 0, 255)
                            else:
                                fb_text = f"잽 성공 ({last_punch_speed:.2f}s)"
                                fb_hex = "#d5ff45"
                        elif left_arm_angle < 115 and l_reach_ratio < 1.55:
                            jab_state, jab_start_time = "GUARD", 0.0

                        # 2. 오른손 스트레이트
                        if (
                            right_arm_angle > 90 or r_velocity > 0.35
                        ) and cross_state == "GUARD":
                            if cross_start_time == 0.0 or (
                                now_wall - cross_start_time > 0.8
                            ):
                                cross_start_time = now_wall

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
                                if cross_start_time > 0:
                                    last_punch_speed = round(
                                        max(
                                            0.04, min(0.80, now_wall - cross_start_time)
                                        ),
                                        2,
                                    )
                                    cross_start_time = 0.0

                            if l_guard_dist > 1.8 or is_l_hand_low:
                                fb_text = "경고: 스트레이트 시 왼손 가드를 올리세요."
                                fb_hex = "#ff5b52"
                                l_arm_color = (0, 0, 255)
                            else:
                                fb_text = f"스트레이트 성공 ({last_punch_speed:.2f}s)"
                                fb_hex = "#d5ff45"
                        elif right_arm_angle < 115 and r_reach_ratio < 1.55:
                            cross_state, cross_start_time = "GUARD", 0.0

                        # 3. 평상시 가드 체크
                        if jab_state == "GUARD" and cross_state == "GUARD":
                            if is_l_hand_low or is_r_hand_low:
                                fb_text = "가드를 올려 턱을 보호하세요."
                                fb_hex = "#f59e0b"
                            else:
                                fb_text = "기본 가드 양호"
                                fb_hex = "#d5ff45"

                for i in range(1, len(left_wrist_trail)):
                    ratio = i / float(len(left_wrist_trail))
                    speed_boost = min(1.0, left_wrist_trail[i][2] / 0.35)
                    thickness = max(1, int(ratio * (3 + 6 * speed_boost)))
                    cv2.line(
                        display_frame,
                        (left_wrist_trail[i - 1][0], left_wrist_trail[i - 1][1]),
                        (left_wrist_trail[i][0], left_wrist_trail[i][1]),
                        (
                            int((220 - 120 * speed_boost) * ratio),
                            int((200 + 55 * speed_boost) * ratio),
                            int((255 * speed_boost) * ratio),
                        ),
                        thickness,
                        cv2.LINE_AA,
                    )

                for i in range(1, len(right_wrist_trail)):
                    ratio = i / float(len(right_wrist_trail))
                    speed_boost = min(1.0, right_wrist_trail[i][2] / 0.35)
                    thickness = max(1, int(ratio * (3 + 6 * speed_boost)))
                    cv2.line(
                        display_frame,
                        (right_wrist_trail[i - 1][0], right_wrist_trail[i - 1][1]),
                        (right_wrist_trail[i][0], right_wrist_trail[i][1]),
                        (
                            int((40 * speed_boost) * ratio),
                            int((150 - 60 * speed_boost) * ratio),
                            int((200 + 55 * speed_boost) * ratio),
                        ),
                        thickness,
                        cv2.LINE_AA,
                    )

                cv2.line(
                    display_frame, nose, shoulder_center, (255, 0, 255), 3, cv2.LINE_AA
                )
                cv2.line(
                    display_frame,
                    l_shoulder,
                    r_shoulder,
                    (255, 0, 255),
                    3,
                    cv2.LINE_AA,
                )
                cv2.line(
                    display_frame, l_shoulder, l_elbow, l_arm_color, 4, cv2.LINE_AA
                )
                cv2.line(
                    display_frame, l_elbow, l_wrist, l_arm_color, 4, cv2.LINE_AA
                )
                cv2.line(
                    display_frame, r_shoulder, r_elbow, r_arm_color, 4, cv2.LINE_AA
                )
                cv2.line(
                    display_frame, r_elbow, r_wrist, r_arm_color, 4, cv2.LINE_AA
                )

                for pt in [nose, l_shoulder, r_shoulder, l_elbow, r_elbow]:
                    cv2.circle(display_frame, pt, 6, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(display_frame, l_wrist, 12, (255, 200, 0), -1, cv2.LINE_AA)
                cv2.circle(display_frame, r_wrist, 12, (0, 140, 255), -1, cv2.LINE_AA)
            else:
                left_wrist_trail.clear()
                right_wrist_trail.clear()
                prev_l_wrist, prev_r_wrist = None, None
                if missing_frames > 20:
                    prev_kpts = None
                    tracked_anchor = None

            if current_mode == "game" and mitt_game.enabled:
                mitt_game.update(
                    display_frame.shape,
                    hands,
                    angles,
                    shoulder_width,
                    timestamp=now_mono,
                )
                if mitt_game.message and now_mono < mitt_game.message_until:
                    fb_text = (
                        f"{mitt_game.message} "
                        f"(남은시간: {mitt_game.remaining:.0f}s)"
                    )
                    fb_hex = "#d5ff45"
                elif mitt_game.finished:
                    fb_text = f"게임 종료! 최종 점수: {mitt_game.score}점"
                    fb_hex = "#38bdf8"

            if current_mode == "game":
                mitt_game.draw(display_frame)

            stats.jab_count = jab_count + cross_count
            stats.sync_game(mitt_game)
            p_score, p_grade = stats.evaluate()
            guard_rate = (
                round(100.0 * stats.good_guard / stats.guard_samples, 1)
                if stats.guard_samples
                else 0.0
            )

            with state_lock:
                if web_state["camera_active"] and not reset_requested:
                    web_state["jab_count"] = jab_count
                    web_state["cross_count"] = cross_count
                    web_state["last_speed"] = last_punch_speed
                    web_state["guard_rate"] = guard_rate
                    web_state["accuracy"] = (
                        p_score if p_score is not None else guard_rate
                    )
                    web_state["posture_score"] = p_score
                    web_state["grade"] = p_grade
                    web_state["score"] = mitt_game.score
                    web_state["combo"] = mitt_game.combo
                    web_state["max_combo"] = mitt_game.max_combo
                    web_state["hits"] = mitt_game.hits
                    web_state["misses"] = mitt_game.misses
                    web_state["game_accuracy"] = round(mitt_game.accuracy, 1)
                    web_state["remaining"] = round(mitt_game.remaining, 1)
                    web_state["game_active"] = mitt_game.enabled
                    web_state["clahe_active"] = clahe_active
                    web_state["fps"] = round(fps_ema, 1)
                    web_state["infer_ms"] = round(infer_ms, 1)
                    web_state["feedback"] = fb_text
                    web_state["status_color"] = fb_hex

            publish_frame(encode_jpeg(display_frame, quality=75))

            elapsed = time.perf_counter() - loop_start
            if elapsed < 0.030:
                time.sleep(0.030 - elapsed)

        except Exception as e:
            print(f"[스트림 처리 오류] {e}")
            publish_frame(encode_jpeg(make_idle_frame("FRAME ERROR - RETRYING")))
            time.sleep(0.15)


def ensure_worker_started():
    global worker_started
    with worker_lock:
        if not worker_started:
            t = threading.Thread(target=camera_worker, daemon=True)
            t.start()
            worker_started = True


def generate_frames():
    ensure_worker_started()
    last_seq = -1
    while True:
        with frame_cond:
            if frame_seq == last_seq:
                frame_cond.wait(timeout=0.5)
            jpeg = latest_jpeg
            last_seq = frame_seq
        if jpeg:
            yield (
                b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                + jpeg
                + b"\r\n"
            )


# ==========================================
# [4. Flask 라우트]
# ==========================================
@app.route("/")
def index():
    ensure_worker_started()
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(), mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/stats")
def stats():
    with state_lock:
        return jsonify(web_state)


@app.route("/camera", methods=["POST"])
def control_camera():
    ensure_worker_started()
    payload = request.get_json(silent=True) or {}
    enabled = bool(payload.get("enabled", True))
    with state_lock:
        web_state["camera_active"] = enabled
        web_state["feedback"] = (
            "카메라 연결 중..." if enabled else "카메라가 꺼졌습니다."
        )
        web_state["status_color"] = "#d5ff45" if enabled else "#8792a2"
    return jsonify({"status": "ok", "camera_active": enabled})


@app.route("/mode", methods=["POST"])
def control_mode():
    global game_stop_requested
    payload = request.get_json(silent=True) or {}
    mode = payload.get("mode", "practice")
    if mode not in ("practice", "game"):
        mode = "practice"
    with state_lock:
        web_state["mode"] = mode
        if mode == "practice":
            game_stop_requested = True
            web_state["game_active"] = False
            web_state["feedback"] = "자세 연습 모드입니다."
        else:
            web_state["feedback"] = "게임 모드입니다. [게임 시작] 버튼을 누르세요."
        web_state["status_color"] = "#d5ff45"
    return jsonify({"status": "ok", "mode": mode})


@app.route("/game/start", methods=["POST"])
def start_game():
    global game_start_requested
    with state_lock:
        web_state["mode"] = "game"
        game_start_requested = True
    return jsonify({"status": "ok"})


@app.route("/game/stop", methods=["POST"])
def stop_game():
    global game_stop_requested
    with state_lock:
        game_stop_requested = True
    return jsonify({"status": "ok"})


@app.route("/game/difficulty", methods=["POST"])
def cycle_game_difficulty():
    with state_lock:
        idx = (
            DIFFICULTY_ORDER.index(web_state["game_difficulty"]) + 1
        ) % len(DIFFICULTY_ORDER)
        nxt = DIFFICULTY_ORDER[idx]
        web_state["game_difficulty"] = nxt
        web_state["feedback"] = f"미트 게임 난이도: {nxt}"
        web_state["status_color"] = "#38bdf8"
    return jsonify({"status": "ok", "game_difficulty": nxt})


@app.route("/clahe/cycle", methods=["POST"])
def cycle_clahe():
    with state_lock:
        nxt = (web_state["clahe_mode"] + 1) % 3
        web_state["clahe_mode"] = nxt
        web_state["clahe_label"] = CLAHE_LABELS[nxt]
    return jsonify({"status": "ok", "clahe_mode": nxt})


@app.route("/hsv/toggle", methods=["POST"])
def toggle_hsv():
    with state_lock:
        web_state["hsv_enabled"] = not web_state["hsv_enabled"]
        val = web_state["hsv_enabled"]
    return jsonify({"status": "ok", "hsv_enabled": val})


@app.route("/filter/cycle", methods=["POST"])
def cycle_filter():
    with state_lock:
        idx = (FILTER_MODES.index(web_state["filter_mode"]) + 1) % len(FILTER_MODES)
        web_state["filter_mode"] = FILTER_MODES[idx]
        val = web_state["filter_mode"]
    return jsonify({"status": "ok", "filter_mode": val})


@app.route("/report/save", methods=["POST"])
def save_report():
    global report_save_requested
    with state_lock:
        report_save_requested = True
    return jsonify({"status": "ok"})


@app.route("/reset", methods=["POST"])
def reset_stats():
    global reset_requested
    with state_lock:
        reset_requested = True
        web_state.update({
            "jab_count": 0,
            "cross_count": 0,
            "last_speed": 0.0,
            "accuracy": 100.0,
            "guard_rate": 0.0,
            "posture_score": None,
            "grade": "미평가",
            "score": 0,
            "combo": 0,
            "max_combo": 0,
            "hits": 0,
            "misses": 0,
            "game_accuracy": 0.0,
            "remaining": 60.0,
            "game_active": False,
            "feedback": "기록이 초기화되었습니다.",
            "status_color": "#d5ff45",
        })
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    ensure_worker_started()
    print("웹 대시보드 실행 중: http://127.0.0.1:5000")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)