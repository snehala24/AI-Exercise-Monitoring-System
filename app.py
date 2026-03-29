import streamlit as st
import base64
import os

# ==== Imports ====
from jumping_jacks import process_jumping_jacks, live_jumping_jacks
from cobra import process_cobra_video, live_cobra
from side_plank import process_side_plank_video, live_side_plank
from plank import process_plank_video, live_plank
from gym_code import process_squat_video, run_squat_live
from mountain_climber import process_mountain_video, run_mountain_live
from pullups import process_pullup_video, run_pullup_live
from pushups import process_pushup_video, run_pushup_live
from standing_march import process_march_video, run_march_live
from arm_circle import process_arm_circle_video, run_arm_circle_live
from ai_feedback import get_ai_feedback

# ================= PAGE =================
st.set_page_config(page_title="AI Fitness Trainer", layout="wide")

# ================= BACKGROUND =================
def get_base64_image(path):
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except Exception as e:
        st.error(f"Image load error: {e}")
        return ""

image_path = "ex_pose.jpg"
bg_image = get_base64_image(image_path)

# ================= CSS =================
if bg_image:
    bg_css = f"""
    background-image:
        linear-gradient(rgba(2,6,23,0.85), rgba(2,6,23,0.95)),
        url("data:image/jpeg;base64,{bg_image}");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
    """
else:
    bg_css = "background: linear-gradient(135deg, #0f172a, #020617);"

st.markdown(f"""
<style>
[data-testid="stAppViewContainer"] {{
    {bg_css}
}}

.card {{
    background: rgba(255,255,255,0.05);
    border-radius: 20px;
    padding: 20px;
    backdrop-filter: blur(12px);
    margin-bottom: 15px;
}}

.stButton>button {{
    background: linear-gradient(90deg,#c084fc,#5eead4);
    border-radius: 999px;
    font-weight: bold;
}}
</style>
""", unsafe_allow_html=True)

# ================= SESSION =================
if "selected_exercise" not in st.session_state:
    st.session_state.selected_exercise = None

# ================= EXERCISES =================
exercises = [
    "Jumping Jacks","Squats","Push-ups",
    "Pull-ups","Mountain Climbers","Plank",
    "Side Plank","Cobra Stretch","Standing March",
    "Arm Circle"
]

# ================= DASHBOARD =================
if st.session_state.selected_exercise is None:

    st.title("🏋️ AI Fitness Trainer")
    st.subheader("Your Weekly Progress")

    cols = st.columns(3)

    for i, ex in enumerate(exercises):
        with cols[i % 3]:

            st.markdown(f"""
            <div class="card">
                <h3>{ex}</h3>
            </div>
            """, unsafe_allow_html=True)

            if st.button(f"Start {ex}", key=ex):
                st.session_state.selected_exercise = ex
                st.rerun()

# ================= EXERCISE PAGE =================
else:

    exercise = st.session_state.selected_exercise

    if st.button("⬅ Back"):
        st.session_state.selected_exercise = None
        st.rerun()

    st.header(exercise)

    mode = st.radio("Mode", ["Upload Video", "Live Camera"], horizontal=True)

    # ================= UPLOAD =================
    if mode == "Upload Video":

        file = st.file_uploader("Upload Video", type=["mp4","avi"])

        if st.button("Analyze"):

            if not file:
                st.warning("Upload video first")
            else:

                with st.spinner("Analyzing..."):

                    if exercise == "Jumping Jacks":
                        video_path, total, correct, incorrect, acc, avg = process_jumping_jacks(file)

                    elif exercise == "Cobra Stretch":
                        video_path, total, correct, incorrect, acc, avg = process_cobra_video(file)

                    elif exercise == "Side Plank":
                        video_path, total, correct, incorrect, acc, avg, feedback = process_side_plank_video(file)

                    elif exercise == "Plank":
                        video_path, feedback, acc = process_plank_video(file)

                    elif exercise == "Squats":
                        video_path, total, correct, incorrect, acc, avg = process_squat_video(file)

                    elif exercise == "Mountain Climbers":
                        video_path, total, correct, incorrect, acc, avg = process_mountain_video(file)

                    elif exercise == "Standing March":
                        video_path, total, correct, incorrect, acc, avg = process_march_video(file)

                    elif exercise == "Arm Circle":
                        video_path, total, correct, incorrect, acc, avg = process_arm_circle_video(file)

                    elif exercise == "Pull-ups":
                        video_path, total, correct, incorrect, acc, avg = process_pullup_video(file)

                    elif exercise == "Push-ups":
                        video_path, total, correct, incorrect, acc, avg = process_pushup_video(file)

                st.success("Done!")
                st.video(video_path)

                st.subheader("Results")

                if exercise == "Plank":
                    st.metric("Accuracy", f"{acc}%")
                    st.metric("Feedback", feedback)
                else:
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Reps", total)
                    c2.metric("Correct", correct)
                    c3.metric("Incorrect", incorrect)
                    c4.metric("Accuracy", f"{acc:.1f}%")

                st.progress(acc/100)

                # ===== FIXED AI FEEDBACK =====
                st.subheader("🤖 AI Feedback")

                try:
                    ai = get_ai_feedback(exercise.lower(), {
                        "total": total if exercise!="Plank" else 1,
                        "correct": correct if exercise!="Plank" else acc,
                        "incorrect": incorrect if exercise!="Plank" else 100-acc,
                        "accuracy": acc,
                        "avg_angle": 170
                    })

                    if not ai:
                        raise ValueError("Empty response")

                    st.success(ai)

                except Exception:
                    st.warning("AI feedback unavailable. Showing default feedback.")
                    st.success(
                        f"Good effort! Your accuracy is {acc:.1f}%. "
                        "Focus on maintaining proper posture and consistency."
                    )

    # ================= LIVE =================
    else:

        start = st.button("▶ Start")
        stop = st.button("⏹ Stop")

        frame_box = st.empty()

        total = correct = incorrect = acc = 0

        if start:

            if exercise == "Jumping Jacks":
                gen = live_jumping_jacks()
            elif exercise == "Cobra Stretch":
                gen = live_cobra()
            elif exercise == "Side Plank":
                gen = live_side_plank()
            elif exercise == "Plank":
                gen = live_plank()
            elif exercise == "Squats":
                gen = run_squat_live()
            elif exercise == "Mountain Climbers":
                gen = run_mountain_live()
            elif exercise == "Standing March":
                gen = run_march_live()
            elif exercise == "Arm Circle":
                gen = run_arm_circle_live()
            elif exercise == "Pull-ups":
                gen = run_pullup_live()
            elif exercise == "Push-ups":
                gen = run_pushup_live()

            for output in gen:

                if output is None or stop:
                    break

                if exercise == "Plank":
                    frame, feedback, acc = output
                else:
                    frame, total, correct, incorrect, acc, angles = output

                frame_box.image(frame, channels="BGR")

        if stop:

            st.success("Session Ended")

            st.subheader("Live Results")

            if exercise == "Plank":
                st.metric("Accuracy", f"{acc}%")
                st.metric("Feedback", feedback)
            else:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Reps", total)
                c2.metric("Correct", correct)
                c3.metric("Incorrect", incorrect)
                c4.metric("Accuracy", f"{acc:.1f}%")

            st.progress(acc/100)

            # ===== FIXED AI FEEDBACK =====
            st.subheader("🤖 AI Feedback")

            try:
                ai = get_ai_feedback(exercise.lower(), {
                    "total": total if exercise!="Plank" else 1,
                    "correct": correct if exercise!="Plank" else acc,
                    "incorrect": incorrect if exercise!="Plank" else 100-acc,
                    "accuracy": acc,
                    "avg_angle": 170
                })

                if not ai:
                    raise ValueError("Empty response")

                st.success(ai)

            except Exception:
                st.warning("AI feedback unavailable. Showing default feedback.")
                st.success(
                    f"Good effort! Your accuracy is {acc:.1f}%. "
                    "Focus on maintaining proper posture and consistency."
                )