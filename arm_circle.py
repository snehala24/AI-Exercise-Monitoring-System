import cv2
import mediapipe as mp
import numpy as np
import tempfile
import os

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils


# ================= ANGLE =================
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = abs(radians * 180.0 / np.pi)
    return 360-angle if angle > 180 else angle


# ================= VIDEO =================
def process_arm_circle_video(uploaded_file):

    temp = tempfile.mkdtemp()
    input_path = os.path.join(temp, "input.mp4")
    output_path = os.path.join(temp, "output.mp4")

    with open(input_path, "wb") as f:
        f.write(uploaded_file.read())

    cap = cv2.VideoCapture(input_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25

    OUTPUT_SIZE = (640, 360)

    out = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*'avc1'),
        fps,
        OUTPUT_SIZE
    )

    reps = correct = incorrect = 0
    stage = "DOWN"
    angle_history = []

    pose = mp_pose.Pose()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)

        angle = 0

        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark

            shoulder = [lm[12].x, lm[12].y]
            elbow = [lm[14].x, lm[14].y]
            wrist = [lm[16].x, lm[16].y]

            angle = calculate_angle(shoulder, elbow, wrist)
            angle_history.append(angle)

            # ===== LOGIC =====
            if angle < 60:
                stage = "DOWN"

            if angle > 150 and stage == "DOWN":
                stage = "UP"

            if angle < 60 and stage == "UP":
                reps += 1
                stage = "DOWN"

                # ✔ Correct check (range coverage)
                if max(angle_history) - min(angle_history) > 80:
                    correct += 1
                else:
                    incorrect += 1

                angle_history = []

            mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        acc = (correct / reps * 100) if reps > 0 else 0

        frame = cv2.resize(frame, OUTPUT_SIZE)

        # ===== UI =====
        cv2.putText(frame, f"Reps: {reps}", (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        cv2.putText(frame, f"Correct: {correct}", (20,80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,200,0), 2)

        cv2.putText(frame, f"Incorrect: {incorrect}", (20,120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

        cv2.putText(frame, f"Accuracy: {acc:.1f}%", (20,160),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

        cv2.putText(frame, f"Angle: {int(angle)}", (450,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        out.write(frame)

    cap.release()
    out.release()

    acc = (correct / reps * 100) if reps > 0 else 0

    return output_path, reps, correct, incorrect, acc, 0


# ================= LIVE =================
def run_arm_circle_live():

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        yield None
        return

    pose = mp_pose.Pose()

    reps = correct = incorrect = 0
    stage = "DOWN"
    angle_history = []

    OUTPUT_SIZE = (640, 360)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)

        angle = 0

        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark

            angle = calculate_angle(
                [lm[12].x, lm[12].y],
                [lm[14].x, lm[14].y],
                [lm[16].x, lm[16].y]
            )

            angle_history.append(angle)

            if angle < 60:
                stage = "DOWN"

            if angle > 150 and stage == "DOWN":
                stage = "UP"

            if angle < 60 and stage == "UP":
                reps += 1
                stage = "DOWN"

                if max(angle_history) - min(angle_history) > 80:
                    correct += 1
                else:
                    incorrect += 1

                angle_history = []

            mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        acc = (correct / reps * 100) if reps > 0 else 0

        frame = cv2.resize(frame, OUTPUT_SIZE)

        cv2.putText(frame, f"Reps: {reps}", (20,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        cv2.putText(frame, f"Acc: {acc:.1f}%", (20,90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

        yield frame, reps, correct, incorrect, acc, []

    cap.release()
    yield None