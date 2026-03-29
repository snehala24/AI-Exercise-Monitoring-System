import cv2
import mediapipe as mp
import numpy as np
import tempfile
import os

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils


def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    return 360-angle if angle > 180 else angle


# =================== UPLOAD MODE ===================
def process_mountain_video(uploaded_file):

    temp = tempfile.mkdtemp()
    input_path = os.path.join(temp, "input.mp4")
    output_path = os.path.join(temp, "output.mp4")

    with open(input_path, "wb") as f:
        f.write(uploaded_file.read())

    cap = cv2.VideoCapture(input_path)
    width, height = int(cap.get(3)), int(cap.get(4))
    fps = int(cap.get(5)) or 25

    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'avc1'), fps, (width, height))

    reps = correct = incorrect = 0
    left_up = right_up = False

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)
            image = frame.copy()

            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark

                left_hip = [lm[23].x, lm[23].y]
                left_knee = [lm[25].x, lm[25].y]
                left_ankle = [lm[27].x, lm[27].y]

                right_hip = [lm[24].x, lm[24].y]
                right_knee = [lm[26].x, lm[26].y]
                right_ankle = [lm[28].x, lm[28].y]

                left_angle = calculate_angle(left_hip, left_knee, left_ankle)
                right_angle = calculate_angle(right_hip, right_knee, right_ankle)

                if left_angle < 70:
                    left_up = True
                if right_angle < 70:
                    right_up = True

                # ✅ ORIGINAL LOGIC (UNCHANGED)
                if left_up and right_up:
                    reps += 1
                    correct += 1
                    left_up = right_up = False

                accuracy = (correct / reps * 100) if reps > 0 else 0

                mp_draw.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

                # ✅ ONLY ADDED INCORRECT DISPLAY
                cv2.putText(image, f"Reps: {reps}", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
                cv2.putText(image, f"Correct: {correct}", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,200,0), 2)
                cv2.putText(image, f"Incorrect: {incorrect}", (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
                cv2.putText(image, f"Accuracy: {accuracy:.1f}%", (30, 160), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)

            out.write(image)

    cap.release()

    acc = (correct / reps * 100) if reps > 0 else 0
    return output_path, reps, correct, incorrect, acc, 0


# =================== LIVE MODE ===================
def run_mountain_live():

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        yield None
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    reps = correct_reps = incorrect_reps = 0
    left_up = right_up = False
    angles = []

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)
            image = frame.copy()

            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark

                left_hip = [lm[23].x, lm[23].y]
                left_knee = [lm[25].x, lm[25].y]
                left_ankle = [lm[27].x, lm[27].y]

                right_hip = [lm[24].x, lm[24].y]
                right_knee = [lm[26].x, lm[26].y]
                right_ankle = [lm[28].x, lm[28].y]

                left_angle = calculate_angle(left_hip, left_knee, left_ankle)
                right_angle = calculate_angle(right_hip, right_knee, right_ankle)

                angles.append((left_angle + right_angle) / 2)

                if left_angle < 70:
                    left_up = True
                if right_angle < 70:
                    right_up = True

                # ✅ ORIGINAL LOGIC (UNCHANGED)
                if left_up and right_up:
                    reps += 1
                    correct_reps += 1
                    left_up = right_up = False

                mp_draw.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            accuracy = (correct_reps / reps * 100) if reps > 0 else 0

            # ✅ DISPLAY FIX ONLY
            cv2.putText(image, f"Reps: {reps}", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 2)
            cv2.putText(image, f"Correct: {correct_reps}", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 2)
            cv2.putText(image, f"Incorrect: {incorrect_reps}", (30, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 2)
            cv2.putText(image, f"Accuracy: {accuracy:.1f}%", (30, 210), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,0), 2)

            yield image, reps, correct_reps, incorrect_reps, accuracy, angles

    cap.release()
    yield None