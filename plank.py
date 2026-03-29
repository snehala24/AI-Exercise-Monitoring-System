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


def get_best_side(lm):
    left = lm[11].visibility + lm[23].visibility + lm[27].visibility
    right = lm[12].visibility + lm[24].visibility + lm[28].visibility
    return [12,24,28] if right > left else [11,23,27]


# ================= UPLOAD VIDEO =================
def process_plank_video(uploaded_file):

    temp = tempfile.mkdtemp()
    input_path = os.path.join(temp, "input.mp4")
    output_path = os.path.join(temp, "output.mp4")

    with open(input_path, "wb") as f:
        f.write(uploaded_file.read())

    cap = cv2.VideoCapture(input_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25

    out = cv2.VideoWriter(output_path,
                          cv2.VideoWriter_fourcc(*"avc1"),
                          fps, (960, 540))

    mp_pose_instance = mp_pose.Pose()

    good_frames = 0
    total_valid_frames = 0
    last_feedback = "NO PERSON"

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = mp_pose_instance.process(rgb)
        img = cv2.resize(frame, (960, 540))

        feedback = "NO PERSON"
        color = (255,255,255)

        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark
            s,h,a = get_best_side(lm)
            k = 25 if s == 11 else 26

            if lm[s].visibility > 0.5 and lm[h].visibility > 0.5 and lm[a].visibility > 0.5:

                total_valid_frames += 1

                shoulder = [lm[s].x, lm[s].y]
                hip = [lm[h].x, lm[h].y]
                knee = [lm[k].x, lm[k].y]
                ankle = [lm[a].x, lm[a].y]

                body_angle = calculate_angle(shoulder, hip, ankle)
                leg_angle = calculate_angle(hip, knee, ankle)
                body_line = abs(lm[s].y - lm[a].y)

                if body_angle >= 160 and leg_angle >= 160 and body_line < 0.12:
                    feedback = "GOOD PLANK"
                    color = (0,255,0)
                    good_frames += 1
                elif body_angle >= 140:
                    feedback = "MEDIUM PLANK"
                    color = (0,255,255)
                else:
                    feedback = "POOR PLANK"
                    color = (0,0,255)

                last_feedback = feedback
                mp_draw.draw_landmarks(img, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        cv2.putText(img, feedback, (40,80), cv2.FONT_HERSHEY_SIMPLEX,1.4,color,3)
        out.write(img)

    cap.release()
    out.release()

    # ===== FINAL ACCURACY ONLY =====
    accuracy = (good_frames / total_valid_frames) * 100 if total_valid_frames > 0 else 0

    return output_path, last_feedback, round(accuracy,1)


# ================= LIVE MODE =================
def live_plank():

    mp_pose_instance = mp_pose.Pose()
    cap = cv2.VideoCapture(0)

    good_frames = 0
    total_frames = 0

    if not cap.isOpened():
        st.error("Camera not found")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = mp_pose_instance.process(rgb)
        img = cv2.resize(frame, (960,540))

        feedback = "NO PERSON"
        color = (255,255,255)

        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark
            s,h,a = get_best_side(lm)
            k = 25 if s == 11 else 26

            if lm[s].visibility > 0.5 and lm[h].visibility > 0.5 and lm[a].visibility > 0.5:

                total_frames += 1

                shoulder = [lm[s].x, lm[s].y]
                hip = [lm[h].x, lm[h].y]
                knee = [lm[k].x, lm[k].y]
                ankle = [lm[a].x, lm[a].y]

                body_angle = calculate_angle(shoulder, hip, ankle)
                leg_angle = calculate_angle(hip, knee, ankle)
                body_line = abs(lm[s].y - lm[a].y)

                if body_angle >= 160 and leg_angle >= 160 and body_line < 0.12:
                    feedback = "GOOD PLANK"; color=(0,255,0); good_frames += 1
                elif body_angle >= 140:
                    feedback = "MEDIUM PLANK"; color=(0,255,255)
                else:
                    feedback = "POOR PLANK"; color=(0,0,255)

                mp_draw.draw_landmarks(img, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        accuracy = (good_frames / total_frames) * 100 if total_frames > 0 else 0

        cv2.putText(img, feedback, (30,60), cv2.FONT_HERSHEY_SIMPLEX,1.3,color,3)
        cv2.putText(img, f"Accuracy: {accuracy:.1f}%", (30,120),
                    cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,0),2)

        yield img, feedback, round(accuracy,1)

    cap.release()