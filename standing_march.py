import cv2
import mediapipe as mp
import numpy as np
import tempfile
import os

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils


# ========= ANGLE =========
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = abs(radians * 180.0 / np.pi)
    return 360-angle if angle > 180 else angle


# ========= VIDEO =========
def process_march_video(uploaded_file):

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

    peak_knee_y = 1.0

    pose = mp_pose.Pose()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)

        angle = 180

        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark

            hip = lm[24]
            knee = lm[26]
            ankle = lm[28]

            hip_y = hip.y
            knee_y = knee.y

            angle = calculate_angle(
                [hip.x, hip.y],
                [knee.x, knee.y],
                [ankle.x, ankle.y]
            )

            # ===== DOWN =====
            if angle > 160:
                if stage == "UP":
                    reps += 1

                    if peak_knee_y < hip_y - 0.05:
                        correct += 1
                    else:
                        incorrect += 1

                stage = "DOWN"
                peak_knee_y = 1.0

            # ===== UP =====
            elif angle < 100:
                stage = "UP"

                if knee_y < peak_knee_y:
                    peak_knee_y = knee_y

            mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        acc = (correct / reps * 100) if reps > 0 else 0

        frame = cv2.resize(frame, OUTPUT_SIZE)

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


# ========= LIVE =========
def run_march_live():

    cap = cv2.VideoCapture(0)
    pose = mp_pose.Pose()

    reps = correct = incorrect = 0
    stage = "DOWN"
    peak_knee_y = 1.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)

        angle = 180

        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark

            hip = lm[24]
            knee = lm[26]
            ankle = lm[28]

            hip_y = hip.y
            knee_y = knee.y

            angle = calculate_angle(
                [hip.x, hip.y],
                [knee.x, knee.y],
                [ankle.x, ankle.y]
            )

            if angle > 160:
                if stage == "UP":
                    reps += 1

                    if peak_knee_y < hip_y - 0.05:
                        correct += 1
                    else:
                        incorrect += 1

                stage = "DOWN"
                peak_knee_y = 1.0

            elif angle < 100:
                stage = "UP"

                if knee_y < peak_knee_y:
                    peak_knee_y = knee_y

            mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        acc = (correct / reps * 100) if reps > 0 else 0

        frame = cv2.resize(frame, (640, 360))

        cv2.putText(frame, f"Reps: {reps}", (20,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        cv2.putText(frame, f"Accuracy: {acc:.1f}%", (20,80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,0), 2)

        cv2.putText(frame, f"Angle: {int(angle)}", (450,40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        yield frame, reps, correct, incorrect, acc, []

    cap.release()