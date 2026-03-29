import cv2
import mediapipe as mp
import numpy as np
import tempfile, os, subprocess

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils


def get_point(lm, idx):
    return [lm[idx].x, lm[idx].y]


# ========================= UPLOAD MODE ========================= #
def process_jumping_jacks(uploaded_file):
    temp = tempfile.mkdtemp()
    input_path = os.path.join(temp, "input.mp4")
    avi_path   = os.path.join(temp, "processed.avi")
    final_mp4  = os.path.join(temp, "final_output.mp4")

    # Save input file
    with open(input_path, "wb") as f:
        f.write(uploaded_file.read())

    cap = cv2.VideoCapture(input_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25

    out_w, out_h = 960, 540
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    out = cv2.VideoWriter(avi_path, fourcc, fps, (out_w, out_h))

    total = correct = incorrect = 0
    state = "DOWN"
    pose = mp_pose.Pose()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (out_w, out_h))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)

        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark

            ls = get_point(lm, mp_pose.PoseLandmark.LEFT_SHOULDER)
            rs = get_point(lm, mp_pose.PoseLandmark.RIGHT_SHOULDER)
            lw = get_point(lm, mp_pose.PoseLandmark.LEFT_WRIST)
            rw = get_point(lm, mp_pose.PoseLandmark.RIGHT_WRIST)
            la = get_point(lm, mp_pose.PoseLandmark.LEFT_ANKLE)
            ra = get_point(lm, mp_pose.PoseLandmark.RIGHT_ANKLE)

            hands_up = lw[1] < ls[1] and rw[1] < rs[1]
            hands_down = lw[1] > ls[1] and rw[1] > rs[1]
            legs_apart = abs(la[0] - ra[0]) > 0.25
            legs_together = abs(la[0] - ra[0]) < 0.15

            form_good = abs(la[0] - ra[0]) > 0.30

            if hands_down and legs_together:
                state = "DOWN"

            if hands_up and legs_apart and state == "DOWN":
                state = "UP"
                total += 1
                if form_good: correct += 1
                else: incorrect += 1

            mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        acc = (correct/total*100) if total else 0

        cv2.putText(frame, f"Total: {total}", (20,60), cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
        cv2.putText(frame, f"Correct: {correct}", (20,110), cv2.FONT_HERSHEY_SIMPLEX,1,(0,200,0),2)
        cv2.putText(frame, f"Incorrect: {incorrect}", (20,160), cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
        cv2.putText(frame, f"Accuracy: {acc:.1f}%", (20,210), cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,0),2)

        out.write(frame)

    cap.release()
    out.release()

    # ==== SUMMARY FRAME ====
    summary = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    cv2.putText(summary, "JUMPING JACK SUMMARY", (200,80), cv2.FONT_HERSHEY_SIMPLEX,1.1,(255,255,255),2)
    cv2.putText(summary, f"Total: {total}", (200,160), cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
    cv2.putText(summary, f"Correct: {correct}", (200,200), cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
    cv2.putText(summary, f"Incorrect: {incorrect}", (200,240), cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
    cv2.putText(summary, f"Accuracy: {acc:.1f}%", (200,280), cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,0),2)

    cap2 = cv2.VideoCapture(avi_path)
    out2 = cv2.VideoWriter(avi_path.replace(".avi","_final.avi"), fourcc, fps, (out_w, out_h))

    while True:
        ret, fr = cap2.read()
        if not ret: break
        out2.write(fr)
    out2.write(summary)
    cap2.release()
    out2.release()

    final_input = avi_path.replace(".avi","_final.avi")
    subprocess.run(["ffmpeg","-y","-i",final_input,"-c:v","libx264","-pix_fmt","yuv420p","-preset","fast",final_mp4],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    return final_mp4, total, correct, incorrect, acc, 0



# ========================= LIVE MODE ========================= #
def live_jumping_jacks():
    cap = cv2.VideoCapture(0)
    pose = mp_pose.Pose()

    total = correct = incorrect = 0
    state = "DOWN"

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (1280, 720))
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)

        if res.pose_landmarks:
            lm = res.pose_landmarks.landmark

            def P(i): return lm[i].x, lm[i].y

            # key points
            ls = P(mp_pose.PoseLandmark.LEFT_SHOULDER)
            rs = P(mp_pose.PoseLandmark.RIGHT_SHOULDER)
            lw = P(mp_pose.PoseLandmark.LEFT_WRIST)
            rw = P(mp_pose.PoseLandmark.RIGHT_WRIST)
            la = P(mp_pose.PoseLandmark.LEFT_ANKLE)
            ra = P(mp_pose.PoseLandmark.RIGHT_ANKLE)

            mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            hands_up = (lw[1] < ls[1]) and (rw[1] < rs[1])
            hands_down = (lw[1] > ls[1]) and (rw[1] > rs[1])

            leg_dist = abs(la[0] - ra[0])
            legs_open = leg_dist > 0.20
            legs_closed = leg_dist < 0.12

            # --- COUNTING LOGIC ---
            if state == "DOWN":
                if hands_up:
                    total += 1
                    if legs_open:
                        correct += 1
                    else:
                        incorrect += 1
                    state = "UP"

            elif state == "UP":
                if hands_down:
                    state = "DOWN"
  
        accuracy = (correct / total * 100) if total else 0

        # --- DISPLAY ---
        cv2.putText(frame, f"Total: {total}", (20,40), cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
        cv2.putText(frame, f"Correct: {correct}", (20,90), cv2.FONT_HERSHEY_SIMPLEX,1,(0,200,0),2)
        cv2.putText(frame, f"Incorrect: {incorrect}", (20,140), cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
        cv2.putText(frame, f"Acc: {accuracy:.1f}%", (20,190), cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,0),2)
        cv2.putText(frame, f"State: {state}", (20,240), cv2.FONT_HERSHEY_SIMPLEX,1,(255,0,255),2)

        yield frame, total, correct, incorrect, accuracy, []

    cap.release()