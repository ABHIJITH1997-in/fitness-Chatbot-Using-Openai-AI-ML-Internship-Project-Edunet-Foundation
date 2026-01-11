import pandas as pd
import cohere
import os
from dotenv import load_dotenv
import streamlit as st

# --------------------------------------------------
# Load environment variables
# --------------------------------------------------
load_dotenv()

COHERE_API_KEY = os.getenv("COHERE_API_KEY")

if not COHERE_API_KEY:
    st.error("❌ COHERE_API_KEY not found. Check your .env file.")
    st.stop()

co = cohere.Client(COHERE_API_KEY)

# --------------------------------------------------
# Dataset Loading
# --------------------------------------------------
def load_exercise_data(csv_file):
    return pd.read_csv(csv_file)

try:
    exercise_data = load_exercise_data("megaGymDataset.csv")
except FileNotFoundError:
    st.error("❌ Dataset file not found: megaGymDataset.csv")
    st.stop()

# --------------------------------------------------
# User Preferences
# --------------------------------------------------
def gather_user_preferences():
    goal = st.selectbox(
        "What's your main fitness goal?",
        ["Weight Loss", "Build Muscle", "Endurance", "General Fitness"]
    )

    experience = st.radio(
        "What's your experience level?",
        ["Beginner", "Intermediate", "Advanced"]
    )

    has_restrictions = st.checkbox("Any injuries or limitations?")
    restrictions = ""
    if has_restrictions:
        restrictions = st.text_input("Describe your injury or limitation")

    return {
        "goal": goal,
        "experience": experience,
        "restrictions": restrictions
    }

# --------------------------------------------------
# Prompt Builder
# --------------------------------------------------
def craft_fitness_prompt(query, prefs):
    return f"""
You are a certified professional fitness trainer.

User Goal: {prefs['goal']}
Experience Level: {prefs['experience']}
Injuries or Limitations: {prefs['restrictions']}

User Question:
{query}

Give a safe, practical, and personalized answer.
"""

# --------------------------------------------------
# Query Processing (CHAT API)
# --------------------------------------------------
def process_query(query, prefs):
    prompt = craft_fitness_prompt(query, prefs)

    response = co.chat(
        message=prompt,
        temperature=0.6
    )

    return response.text.strip()
# --------------------------------------------------
# Streamlit UI
# --------------------------------------------------
st.title("🏋️ Fitness Knowledge Bot")

user_preferences = gather_user_preferences()
user_input = st.text_input("Ask me about workouts or fitness...")

if st.button("Submit"):
    if user_input.strip():
        answer = process_query(user_input, user_preferences)
        st.markdown("### 🤖 Chatbot Response")
        st.write(answer)
    else:
        st.warning("Please enter a question.")
