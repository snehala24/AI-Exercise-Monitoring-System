import cv2
import mediapipe as mp
import numpy as np
import tempfile
import os
import streamlit as st
from collections import deque

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils


# ---------------- ANGLE FUNCTION ----------------
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = abs(radians * 180 / np.pi)
    return 360 - angle if angle > 180 else angle


# =====================================================
# ================= UPLOAD VIDEO MODE =================
# =====================================================
def process_cobra_video(uploaded_file):

    temp = tempfile.mkdtemp()
    input_path = os.path.join(temp, "input.mp4")
    output_path = os.path.join(temp, "output.mp4")

    with open(input_path, "wb") as f:
        f.write(uploaded_file.read())

    cap = cv2.VideoCapture(input_path)
    width, height = int(cap.get(3)), int(cap.get(4))
    fps = int(cap.get(5)) or 25

    out = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"avc1"),
        fps,
        (width, height)
    )

    cobra = correct = incorrect = 0
    display_pos = "REST"
    hold_frames = 0
    HOLD_THRESHOLD = int(fps * 2)

    spine_history = deque(maxlen=15)

    with mp_pose.Pose(min_detection_confidence=0.5,
                      min_tracking_confidence=0.5) as pose:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)
            image = frame.copy()

            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark

                shoulder = [lm[11].x, lm[11].y]
                elbow = [lm[13].x, lm[13].y]
                wrist = [lm[15].x, lm[15].y]
                hip = [lm[23].x, lm[23].y]
                knee = [lm[25].x, lm[25].y]

                spine_angle = calculate_angle(shoulder, hip, knee)
                elbow_angle = calculate_angle(shoulder, elbow, wrist)

                spine_history.append(spine_angle)

                if spine_angle > 160:
                    display_pos = "REST"
                    hold_frames = 0

                elif spine_angle < 150:
                    display_pos = "COBRA"
                    hold_frames += 1

                    if hold_frames == HOLD_THRESHOLD:
                        cobra += 1
                        if elbow_angle > 150 and spine_angle < 140:
                            correct += 1
                        else:
                            incorrect += 1

                mp_draw.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            acc = (correct / cobra * 100) if cobra > 0 else 0

            cv2.putText(image, f"Reps: {cobra}", (30,40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
            cv2.putText(image, f"Correct: {correct}", (30,80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
            cv2.putText(image, f"Incorrect: {incorrect}", (30,120),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
            cv2.putText(image, f"Acc: {acc:.1f}%", (30,160),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)

            out.write(image)

    cap.release()
    out.release()
    return output_path, cobra, correct, incorrect, acc, 0


# =====================================================
# ===================== LIVE MODE =====================
# =====================================================
def live_cobra():
    import streamlit as st
    import cv2
    import mediapipe as mp
    import numpy as np
    from collections import deque

    mp_pose = mp.solutions.pose
    mp_draw = mp.solutions.drawing_utils

    # ------------------- INIT STREAMLIT STATE -------------------
    if "cobra_live" not in st.session_state:
        st.session_state.cobra_live = False

    # ------------------- TOGGLE BUTTON (OUTSIDE CAPTURE LOOP) -------------------
    toggle_label = "Stop Live" if st.session_state.cobra_live else "Start Live"
    if st.button(toggle_label, key="cobra_live_btn"):
        st.session_state.cobra_live = not st.session_state.cobra_live

    # ------------------- CAMERA SETUP -------------------
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("🚨 Camera not detected!")
        return

    # Force Full Resolution (Full-Body capture)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    total = correct = incorrect = 0
    angles = []

    hold_frames = 0
    fps = 25
    HOLD_THRESHOLD = int(fps * 2)  # 2 seconds hold

    # ------------------- POSE DETECTOR -------------------
    with mp_pose.Pose(min_detection_confidence=0.5,
                      min_tracking_confidence=0.5) as pose:

        # --------------- LIVE LOOP ---------------
        while st.session_state.cobra_live:
            ret, frame = cap.read()
            if not ret:
                break

            # Resize for Full Body (widescreen)
            frame = cv2.resize(frame, (1920, 1080))

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)
            image = frame.copy()

            angle = 0

            if res.pose_landmarks:
                lm = res.pose_landmarks.landmark
                shoulder=[lm[11].x, lm[11].y]
                elbow=[lm[13].x, lm[13].y]
                wrist=[lm[15].x, lm[15].y]
                hip=[lm[23].x, lm[23].y]
                knee=[lm[25].x, lm[25].y]

                # Angle calc
                a = np.array(shoulder)
                b = np.array(hip)
                c = np.array(knee)
                radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
                angle = abs(radians * 180.0 / np.pi)
                if angle > 180:
                    angle = 360 - angle

                angles.append(angle)

                # Simple cobra hold logic
                if angle < 150:
                    hold_frames += 1
                    if hold_frames == HOLD_THRESHOLD:
                        total += 1
                        if angle < 140:
                            correct += 1
                        else:
                            incorrect += 1
                else:
                    hold_frames = 0

                mp_draw.draw_landmarks(image, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            acc = (correct / total * 100) if total > 0 else 0

            # ----- UI Overlay -----
            cv2.putText(image, f"Reps: {total}", (20,60), cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
            cv2.putText(image, f"Correct: {correct}", (20,130), cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
            cv2.putText(image, f"Incorrect: {incorrect}", (20,200), cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
            cv2.putText(image, f"Acc: {acc:.1f}%", (20,270), cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,0),2)
            cv2.putText(image, f"Angle: {int(angle)}", (1650,70), cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)

            # Return 6 values
            yield image, total, correct, incorrect, acc, angles

    # Cleanup when stopped
    cap.release()
    cv2.destroyAllWindows()
    yield None