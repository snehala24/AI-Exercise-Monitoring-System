import cv2
import mediapipe as mp
import numpy as np
import tempfile
import os

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils


def calc_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    r = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = abs(r * 180.0 / np.pi)
    return 360 - angle if angle > 180 else angle


# ==========================================================
# ================== UPLOAD VIDEO MODE =====================
# ==========================================================
# =====================================================
# ========== UPLOAD VIDEO PROCESS (FIXED) =============
# =====================================================
def process_pushup_video(file):
    temp = tempfile.mkdtemp()
    input_path = os.path.join(temp, "input.mp4")
    output_path = os.path.join(temp, "output.mp4")

    # Save uploaded file
    with open(input_path, "wb") as f:
        f.write(file.read())

    cap = cv2.VideoCapture(input_path)
    w, h = int(cap.get(3)), int(cap.get(4))
    fps = int(cap.get(5)) or 25

    # IMPORTANT: use avc1 for browser playback!
    out = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*'avc1'),
        fps,
        (w, h)
    )

    total = correct = incorrect = 0
    position = "UP"
    angles = []

    with mp_pose.Pose(min_detection_confidence=0.5,
                      min_tracking_confidence=0.5) as pose:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)
            img = frame.copy()

            if res.pose_landmarks:
                lm = res.pose_landmarks.landmark
                L = lambda p: [lm[p].x, lm[p].y]

                ls, le, lw = L(11), L(13), L(15)
                rs, re, rw = L(12), L(14), L(16)

                la = calc_angle(ls, le, lw)
                ra = calc_angle(rs, re, rw)
                avg = (la + ra) / 2
                angles.append(avg)

                # push-up logic
                if la > 160 and ra > 160:
                    position = "UP"
                if la < 90 and ra < 90 and position == "UP":
                    total += 1
                    position = "DOWN"
                    if 70 <= la <= 100 and 70 <= ra <= 100:
                        correct += 1
                    else:
                        incorrect += 1

                mp_draw.draw_landmarks(img, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

                # overlay live stats
                cv2.putText(img, f"Reps: {total}", (30,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
                cv2.putText(img, f"Correct: {correct}", (30,80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,200,0), 2)
                cv2.putText(img, f"Incorrect: {incorrect}", (30,120), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
                acc = (correct/total*100) if total>0 else 0
                cv2.putText(img, f"Acc: {acc:.1f}%", (30,160), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,0), 2)

                # angle top-right
                cv2.putText(img, f"Elbow Angle: {avg:.1f}", (w-260, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

            out.write(img)

    cap.release()
    out.release()

    avg_angle = sum(angles)/len(angles) if angles else 0
    acc = (correct/total*100) if total else 0

    return output_path, total, correct, incorrect, acc, avg_angle

# ==========================================================
# ===================== LIVE MODE ==========================
# ==========================================================
def run_pushup_live():
    import cv2
    import mediapipe as mp
    import numpy as np

    mp_pose = mp.solutions.pose
    mp_draw = mp.solutions.drawing_utils

    def calc_angle(a, b, c):
        a, b, c = np.array(a), np.array(b), np.array(c)
        r = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
        angle = abs(r * 180.0 / np.pi)
        return 360 - angle if angle > 180 else angle

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    total = correct = incorrect = 0
    position = "UP"
    angles = []

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (1280, 720))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)

            if res.pose_landmarks:
                l = res.pose_landmarks.landmark
                L = lambda p: [l[p].x, l[p].y]

                ls, le, lw = L(11), L(13), L(15)
                rs, re, rw = L(12), L(14), L(16)

                la = calc_angle(ls, le, lw)
                ra = calc_angle(rs, re, rw)

                avg_angle = (la + ra) / 2
                angles.append(avg_angle)

                if la > 160 and ra > 160:
                    position = "UP"
                if la < 90 and ra < 90 and position == "UP":
                    total += 1
                    position = "DOWN"
                    if 70 <= la <= 100 and 70 <= ra <= 100:
                        correct += 1
                    else:
                        incorrect += 1

                mp_draw.draw_landmarks(frame, res.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            acc = (correct / total * 100) if total else 0

            cv2.putText(frame, f"Reps: {total}", (30,50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 2)
            cv2.putText(frame, f"Correct: {correct}", (30,100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,200,0), 2)
            cv2.putText(frame, f"Incorrect: {incorrect}", (30,150), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,0,255), 2)
            cv2.putText(frame, f"Acc: {acc:.1f}%", (30,200), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,0), 2)
            cv2.putText(frame, f"Elbow Angle: {avg_angle:.1f}", (900, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0,255,255), 2)

            yield (frame, total, correct, incorrect, acc, angles)

    cap.release()
    yield None