import os
from groq import Groq

MODEL_NAME = "llama-3.1-8b-instant"

def get_ai_feedback(exercise, metrics):
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return "⚠️ Missing GROQ_API_KEY. AI feedback disabled."

    client = Groq(api_key=api_key)

    prompt = f"""
You are a certified fitness trainer. Analyze this {exercise} workout session:

Total reps: {metrics['total']}
Correct reps: {metrics['correct']}
Incorrect reps: {metrics['incorrect']}
Accuracy: {metrics['accuracy']}%
Average angle: {metrics['avg_angle']} degrees

Provide structured coaching with:

1. Performance Summary
2. Form Evaluation
3. Correction Tips (bullet points)
4. Motivation Message
"""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"⚠️ AI Feedback Error: {str(e)}"