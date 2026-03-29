import cv2
import mediapipe as mp
import numpy as np
import tempfile
import os
import streamlit as st

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils


def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = abs(radians * 180.0 / np.pi)
    return 360 - angle if angle > 180 else angle


# =====================================================
# ================= UPLOAD VIDEO MODE =================
# =====================================================
def process_side_plank_video(uploaded_file):

    temp = tempfile.mkdtemp()
    input_path = os.path.join(temp, "input.mp4")
    output_path = os.path.join(temp, "output.mp4")

    with open(input_path, "wb") as f:
        f.write(uploaded_file.read())

    cap = cv2.VideoCapture(input_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25

    out_w, out_h = 960, 540
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    out = cv2.VideoWriter(output_path, fourcc, fps, (out_w, out_h))

    good = medium = poor = 0
    mp_pose_instance = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = mp_pose_instance.process(rgb)
        img = cv2.resize(frame, (out_w, out_h))

        feedback = "NO PERSON"
        color = (255, 255, 255)
        angle = 0

        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark

            shoulder = [lm[11].x, lm[11].y]
            hip = [lm[23].x, lm[23].y]
            ankle = [lm[27].x, lm[27].y]

            if lm[11].visibility < 0.5 or lm[23].visibility < 0.5 or lm[27].visibility < 0.5:
                feedback = "BAD VIEW"
                color = (0, 0, 255)
            else:
                angle = calculate_angle(shoulder, hip, ankle)

                shoulder_y, hip_y, ankle_y = lm[11].y, lm[23].y, lm[27].y
                hip_drop = hip_y - shoulder_y
                leg_flat = hip_y - ankle_y

                if angle >= 165 and hip_drop < 0.05 and leg_flat < 0.07:
                    feedback = "GOOD SIDE PLANK"
                    color = (0, 255, 0)
                    good += 1
                elif angle >= 150 or hip_drop < 0.12:
                    feedback = "MEDIUM SIDE PLANK"
                    color = (0, 255, 255)
                    medium += 1
                else:
                    feedback = "POOR SIDE PLANK"
                    color = (0, 0, 255)
                    poor += 1

                mp_draw.draw_landmarks(img, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        cv2.putText(img, feedback, (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 3)
        cv2.putText(img, f"Angle: {int(angle)}", (800, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)

        out.write(img)

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    # ===== FINAL RESULT =====
    if not os.path.exists(output_path) or os.path.getsize(output_path) < 20000:
        return None, 0, 0, 0, 0, 0, "NO RESULT"

    total = max(1, good + medium + poor)
    accuracy = (good / total) * 100

    # 🔥 FINAL FORM DECISION
    if good >= medium and good >= poor:
        final_feedback = "GOOD SIDE PLANK"
    elif medium >= poor:
        final_feedback = "MEDIUM SIDE PLANK"
    else:
        final_feedback = "POOR SIDE PLANK"

    return output_path, total, good, poor, accuracy, 0, final_feedback


# =====================================================
# ===================== LIVE MODE =====================
# =====================================================
def live_side_plank():

    mp_pose_instance = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        st.error("🚨 Camera not detected!")
        return

    good = medium = poor = 0
    angles = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = mp_pose_instance.process(rgb)
        img = cv2.resize(frame, (960, 540))

        feedback = "NO PERSON"
        color = (255, 255, 255)
        angle = 0

        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark
            shoulder=[lm[11].x, lm[11].y]
            hip=[lm[23].x, lm[23].y]
            ankle=[lm[27].x, lm[27].y]

            if lm[11].visibility>0.5 and lm[23].visibility>0.5 and lm[27].visibility>0.5:
                angle = calculate_angle(shoulder, hip, ankle)
                angles.append(angle)

                shoulder_y, hip_y, ankle_y = lm[11].y, lm[23].y, lm[27].y
                hip_drop = hip_y - shoulder_y
                leg_flat = hip_y - ankle_y

                if angle >= 165 and hip_drop < 0.05 and leg_flat < 0.07:
                    feedback = "GOOD SIDE PLANK"; color=(0,255,0); good+=1
                elif angle >= 150 or hip_drop < 0.12:
                    feedback = "MEDIUM SIDE PLANK"; color=(0,255,255); medium+=1
                else:
                    feedback = "POOR SIDE PLANK"; color=(0,0,255); poor+=1

                mp_draw.draw_landmarks(img, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        total = max(1, good+medium+poor)
        accuracy = (good/total)*100

        cv2.putText(img, feedback, (30, 60), cv2.FONT_HERSHEY_SIMPLEX,1.2,color,3)
        cv2.putText(img, f"Acc: {accuracy:.1f}%", (30,120), cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,0),2)

        yield img, total, good, poor, accuracy, angles

    cap.release()
    cv2.destroyAllWindows()