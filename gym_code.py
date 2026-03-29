import cv2
import mediapipe as mp
import numpy as np
import tempfile
import os
import streamlit as st

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

def calculate_angle(a, b, c):
    a,b,c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1],c[0]-b[0]) - np.arctan2(a[1]-b[1],a[0]-b[0])
    angle = abs(radians * 180.0/np.pi)
    return 360-angle if angle>180 else angle


# =================== UPLOAD MODE ===================
def process_squat_video(uploaded_file):

    temp = tempfile.mkdtemp()
    input_path = os.path.join(temp, "input.mp4")
    output_path = os.path.join(temp, "output.mp4")

    with open(input_path, "wb") as f:
        f.write(uploaded_file.read())

    cap = cv2.VideoCapture(input_path)
    width, height = int(cap.get(3)), int(cap.get(4))
    fps = int(cap.get(5)) or 25

    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'avc1'), fps, (width,height))

    total = correct = incorrect = 0
    position = "UP"

    pose = mp_pose.Pose(min_detection_confidence=0.6, min_tracking_confidence=0.6)

    with pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)
            image = frame.copy()

            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark

                lh = [lm[mp_pose.PoseLandmark.LEFT_HIP].x, lm[mp_pose.PoseLandmark.LEFT_HIP].y]
                lk = [lm[mp_pose.PoseLandmark.LEFT_KNEE].x, lm[mp_pose.PoseLandmark.LEFT_KNEE].y]
                la = [lm[mp_pose.PoseLandmark.LEFT_ANKLE].x, lm[mp_pose.PoseLandmark.LEFT_ANKLE].y]

                rh = [lm[mp_pose.PoseLandmark.RIGHT_HIP].x, lm[mp_pose.PoseLandmark.RIGHT_HIP].y]
                rk = [lm[mp_pose.PoseLandmark.RIGHT_KNEE].x, lm[mp_pose.PoseLandmark.RIGHT_KNEE].y]
                ra = [lm[mp_pose.PoseLandmark.RIGHT_ANKLE].x, lm[mp_pose.PoseLandmark.RIGHT_ANKLE].y]

                left_angle = calculate_angle(lh, lk, la)
                right_angle = calculate_angle(rh, rk, ra)

                if left_angle>160 and right_angle>160:
                    position="UP"

                if left_angle<100 and right_angle<100 and position=="UP":
                    position="DOWN"
                    total+=1
                    if 80<left_angle<100 and 80<right_angle<100:
                        correct+=1
                    else:
                        incorrect+=1

                mp_draw.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

                acc = (correct/total*100) if total>0 else 0
                cv2.putText(image,f"Total: {total}",(30,40),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
                cv2.putText(image,f"Correct: {correct}",(30,80),cv2.FONT_HERSHEY_SIMPLEX,1,(0,200,0),2)
                cv2.putText(image,f"Incorrect: {incorrect}",(30,120),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
                cv2.putText(image,f"Acc: {acc:.1f}%",(30,160),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,0),2)

            out.write(image)

    cap.release()

    acc = (correct/total*100) if total>0 else 0

    # === SUMMARY SCREEN WITHOUT FEEDBACK ===
    for _ in range(fps*4):
        summary = np.zeros((height,width,3),dtype=np.uint8)
        cv2.putText(summary,"SQUAT SUMMARY",(width//4,80),cv2.FONT_HERSHEY_SIMPLEX,1.4,(0,255,255),3)
        cv2.putText(summary,f"Total: {total}",(100,160),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
        cv2.putText(summary,f"Correct: {correct}",(100,220),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
        cv2.putText(summary,f"Incorrect: {incorrect}",(100,280),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
        cv2.putText(summary,f"Acc: {acc:.1f}%",(100,340),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,0),2)
        out.write(summary)

    out.release()

    # RETURN METRICS FOR AI FEEDBACK
    return output_path, total, correct, incorrect, acc, 0



# =================== LIVE MODE ===================
import cv2
import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

def calculate_angle(a, b, c):
    a,b,c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1],c[0]-b[0]) - np.arctan2(a[1]-b[1],a[0]-b[0])
    angle = abs(radians * 180.0/np.pi)
    return 360-angle if angle>180 else angle


def run_squat_live():

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        yield None
        return

    # better pose view
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    total = correct = incorrect = 0
    position = "UP"
    angles = []

    with mp_pose.Pose(
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    ) as pose:

        while True:   # generator loop
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)
            image = frame.copy()

            if res.pose_landmarks:
                lm = res.pose_landmarks.landmark

                lh=[lm[mp_pose.PoseLandmark.LEFT_HIP].x,lm[mp_pose.PoseLandmark.LEFT_HIP].y]
                lk=[lm[mp_pose.PoseLandmark.LEFT_KNEE].x,lm[mp_pose.PoseLandmark.LEFT_KNEE].y]
                la=[lm[mp_pose.PoseLandmark.LEFT_ANKLE].x,lm[mp_pose.PoseLandmark.LEFT_ANKLE].y]

                rh=[lm[mp_pose.PoseLandmark.RIGHT_HIP].x,lm[mp_pose.PoseLandmark.RIGHT_HIP].y]
                rk=[lm[mp_pose.PoseLandmark.RIGHT_KNEE].x,lm[mp_pose.PoseLandmark.RIGHT_KNEE].y]
                ra=[lm[mp_pose.PoseLandmark.RIGHT_ANKLE].x,lm[mp_pose.PoseLandmark.RIGHT_ANKLE].y]

                left_angle = calculate_angle(lh, lk, la)
                right_angle = calculate_angle(rh, rk, ra)
                angles.append((left_angle + right_angle) / 2)

                if left_angle > 160 and right_angle > 160:
                    position = "UP"

                if left_angle < 100 and right_angle < 100 and position == "UP":
                    position = "DOWN"
                    total += 1
                    if 80 < left_angle < 100 and 80 < right_angle < 100:
                        correct += 1
                    else:
                        incorrect += 1

                mp_draw.draw_landmarks(image, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            acc = (correct / total * 100) if total > 0 else 0

            cv2.putText(image,f"Reps: {total}",(30,50),cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
            cv2.putText(image,f"Correct: {correct}",(30,100),cv2.FONT_HERSHEY_SIMPLEX,1,(0,200,0),2)
            cv2.putText(image,f"Incorrect: {incorrect}",(30,150),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
            cv2.putText(image,f"Accuracy: {acc:.1f}%",(30,200),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,0),2)

            yield image, total, correct, incorrect, acc, angles

    cap.release()
    yield None