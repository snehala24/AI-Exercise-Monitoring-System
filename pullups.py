import cv2
import mediapipe as mp
import numpy as np
import tempfile
import os

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils


def calculate_y(a, b):
    return (a + b) / 2


# ==========================================================
# =============== UPLOAD VIDEO PROCESSING ==================
# ==========================================================
def process_pullup_video(uploaded_file):

    temp = tempfile.mkdtemp()
    input_path = os.path.join(temp, "input.mp4")
    output_path = os.path.join(temp, "output.mp4")

    with open(input_path, "wb") as f:
        f.write(uploaded_file.read())

    cap = cv2.VideoCapture(input_path)

    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    width = int(cap.get(3))
    height = int(cap.get(4))

    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'avc1'), fps, (width, height))

    total = correct = incorrect = 0
    stage = "READY"
    form_okay = True

    pose = mp_pose.Pose(min_detection_confidence=0.6, min_tracking_confidence=0.6)

    with pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)
            image = frame.copy()

            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark

                nose_y = lm[mp_pose.PoseLandmark.NOSE].y
                lw_y = lm[mp_pose.PoseLandmark.LEFT_WRIST].y
                rw_y = lm[mp_pose.PoseLandmark.RIGHT_WRIST].y
                ls_y = lm[mp_pose.PoseLandmark.LEFT_SHOULDER].y
                rs_y = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER].y

                wrist_y = calculate_y(lw_y, rw_y)
                shoulder_y = calculate_y(ls_y, rs_y)

                # ========== PULL-UP REP LOGIC ==========
                if nose_y < wrist_y - 0.04 and stage == "READY":
                    stage = "UP"
                    form_okay = True

                if stage == "UP" and nose_y > wrist_y:
                    form_okay = False

                if shoulder_y > wrist_y + 0.05 and stage == "UP":
                    stage = "READY"
                    total += 1
                    if form_okay:
                        correct += 1
                    else:
                        incorrect += 1

                mp_draw.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            accuracy = (correct / total * 100) if total > 0 else 0

            cv2.putText(image, f"Total: {total}", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
            cv2.putText(image, f"Correct: {correct}", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,200,0), 2)
            cv2.putText(image, f"Incorrect: {incorrect}", (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
            cv2.putText(image, f"Acc: {accuracy:.1f}%", (30, 160), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)

            out.write(image)

    cap.release()
    out.release()

    acc = (correct / total * 100) if total > 0 else 0

    # AI FEEDBACK compatibility (avg_angle not used so set to 0)
    return output_path, total, correct, incorrect, acc, 0



# ==========================================================
# ==================== LIVE MODE ===========================
# ==========================================================
def run_pullup_live():

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        yield None
        return

    # Wide + Laptop height friendly
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    total = correct = incorrect = 0
    stage = "READY"
    form_okay = True
    angles = []

    with mp_pose.Pose(
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    ) as pose:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # keep straight + resize correctly
            frame = cv2.resize(frame, (960, 720))

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)
            image = frame.copy()

            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark

                nose_y = lm[mp_pose.PoseLandmark.NOSE].y
                lw_y = lm[mp_pose.PoseLandmark.LEFT_WRIST].y
                rw_y = lm[mp_pose.PoseLandmark.RIGHT_WRIST].y
                ls_y = lm[mp_pose.PoseLandmark.LEFT_SHOULDER].y
                rs_y = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER].y

                wrist_y = (lw_y + rw_y) / 2
                shoulder_y = (ls_y + rs_y) / 2

                if nose_y < wrist_y - 0.04 and stage == "READY":
                    stage = "UP"
                    form_okay = True

                if stage == "UP" and nose_y > wrist_y:
                    form_okay = False

                if shoulder_y > wrist_y + 0.05 and stage == "UP":
                    stage = "READY"
                    total += 1
                    if form_okay:
                        correct += 1
                    else:
                        incorrect += 1

                mp_draw.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            acc = (correct / total * 100) if total > 0 else 0

            cv2.putText(image, f"Reps: {total}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 3)
            cv2.putText(image, f"Correct: {correct}", (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,200,0), 3)
            cv2.putText(image, f"Incorrect: {incorrect}", (30, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 3)
            cv2.putText(image, f"Accuracy: {acc:.1f}%", (30, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,0), 3)

            yield image, total, correct, incorrect, acc, angles

    cap.release()
    yield None