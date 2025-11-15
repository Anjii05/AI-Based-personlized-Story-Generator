"""
Configuration file for the Personalized Story Generator project.
"""
# Gemini API Configuration
import os
from pathlib import Path
try:
    from dotenv import load_dotenv  # type: ignore
    # Load .env specifically from this project directory (not the CWD)
    _ENV_PATH = Path(__file__).resolve().parent / ".env"
    load_dotenv(dotenv_path=_ENV_PATH)
except Exception:
    # dotenv is optional; if unavailable, environment variables must already be set
    pass
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "YOUR_NEW_API_KEY_HERE"

# Dataset Configuration
WRITING_PROMPTS_DATASET = "squad"
SURVEY_DATASET_PATH = "data/survey_preferences.csv"

# ML Model Configuration
N_CLUSTERS = 5
RANDOM_STATE = 42
TEST_SIZE = 0.2

# Story Generation Configuration
MAX_STORY_LENGTH = 500
TEMPERATURE = 0.8
