"""
Story generator module for the Personalized Story Generator project.
Handles Gemini API integration for generating personalized stories.
"""
from dotenv import load_dotenv
import os
from pathlib import Path
import google.generativeai as genai  # type: ignore
import config
import time
from typing import List, Dict

# Load .env if present
try:
    _ENV_PATH = Path(__file__).resolve().parent / ".env"
    load_dotenv(dotenv_path=_ENV_PATH)
except Exception:
    pass

class StoryGenerator:
    """Generates personalized stories using Gemini AI."""

    # Supported Gemini models for v1beta
    FALLBACK_MODELS = [
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        "gemini-1.5-flash",
        "gemini-1.5-flash-8b",
        "gemini-1.5-pro"
    ]

    def __init__(self, api_key: str = None, model_name: str = "gemini-2.0-flash"):
        """Initialize Gemini Story Generator."""
        raw_key = (
            api_key
            or os.getenv("GEMINI_API_KEY")
            or os.getenv("GOOGLE_API_KEY")
            or getattr(config, "GEMINI_API_KEY", None)
        )

        if isinstance(raw_key, str):
            raw_key = raw_key.replace("\ufeff", "").strip().strip('"').strip("'")

        self.api_key = raw_key
        self.requested_model = model_name
        self.model_name = None
        self.model = None
        self.is_initialized = False

        if self.api_key and self.api_key not in {"", "YOUR_NEW_API_KEY_HERE"}:
            self._initialize_gemini_with_fallbacks()
        else:
            print("Warning: Gemini API key not set. Please configure your API key in config.py")

    def _initialize_single_model(self, model_candidate: str) -> bool:
        """Try to initialize a single Gemini model."""
        try:
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel(model_candidate)
            self.model_name = model_candidate
            self.is_initialized = True
            print(f"Gemini API initialized with model: {self.model_name}")
            return True
        except Exception as e:
            print(f"Model init failed for '{model_candidate}': {e}")
            self.model = None
            self.is_initialized = False
            return False

    def _initialize_gemini_with_fallbacks(self):
        """Try requested model first, then fallback models."""
        candidates = [self.requested_model] + [m for m in self.FALLBACK_MODELS if m != self.requested_model]
        for candidate in candidates:
            if self._initialize_single_model(candidate):
                return
        print("Error: Failed to initialize any Gemini model. Check API key and model availability.")
        self.is_initialized = False

    def create_story_prompt(self, user_preferences: Dict, selected_prompts: List[str] = None) -> str:
        """Builds a structured prompt for story generation."""
        genre = user_preferences.get('genre', 'Fantasy')
        mood = user_preferences.get('mood', 'Whimsical')
        character_type = user_preferences.get('character_type', 'Talking Cat')
        age_group = user_preferences.get('age_group', 'Young Adult')
        story_length = user_preferences.get('story_length', 'Short')
        theme = user_preferences.get('preferred_theme', 'Magic')

        prompt = f"Write a {mood.lower()} {genre.lower()} story featuring a {character_type}. "
        prompt += f"Target audience: {age_group}. Story length: {story_length}. Theme: {theme}.\n"

        if selected_prompts:
            prompt += "\nInspiration from prompts:\n"
            for i, p in enumerate(selected_prompts[:3], 1):
                prompt += f"{i}. {p}\n"
            prompt += "\nUse these to inspire the story but write something original.\n"

        if story_length.lower() == 'short':
            prompt += "Keep the story concise (100–200 words)."
        elif story_length.lower() == 'medium':
            prompt += "Write a medium-length story (300–400 words)."
        else:
            prompt += "Write a long story (500–600 words)."

        return prompt

    def _parse_response_text(self, response) -> str:
        """Parse response from Gemini API safely."""
        if response is None:
            return ""
        if hasattr(response, "text") and isinstance(response.text, str):
            return response.text
        try:
            if hasattr(response, "candidates") and response.candidates:
                first = response.candidates[0]
                if hasattr(first, "content") and hasattr(first.content, "parts") and first.content.parts:
                    part = first.content.parts[0]
                    return getattr(part, "text", "") or ""
        except Exception:
            pass
        try:
            if hasattr(response, "parts") and response.parts:
                return ''.join([getattr(p, "text", "") for p in response.parts])
        except Exception:
            pass
        return ""

    def generate_story(self, user_preferences: Dict, selected_prompts: List[str] = None) -> Dict:
        """Generate a story using Gemini API."""
        if not self.is_initialized or self.model is None:
            return {'success': False, 'error': 'Gemini API not initialized', 'story': None}
        try:
            story_prompt = self.create_story_prompt(user_preferences, selected_prompts or [])
            generation_cfg = genai.types.GenerationConfig(
                temperature=getattr(config, "TEMPERATURE", 0.7),
                max_output_tokens=getattr(config, "MAX_STORY_LENGTH", 600)
            )
            response = self.model.generate_content(story_prompt, generation_config=generation_cfg)
            story_text = self._parse_response_text(response)
            if story_text.strip():
                return {
                    'success': True,
                    'story': story_text.strip(),
                    'word_count': len(story_text.split()),
                    'user_preferences': user_preferences,
                    'prompt_used': story_prompt,
                    'model_used': self.model_name
                }
            return {'success': False, 'error': 'No story generated (empty response)', 'story': None}
        except Exception as e:
            return {'success': False, 'error': str(e), 'story': None}

    def generate_story_with_retry(self, user_preferences: Dict, selected_prompts: List[str] = None, max_retries: int = 3) -> Dict:
        """Retry generating a story if first attempts fail."""
        last_result = {'success': False, 'error': 'Unknown', 'story': None}
        backoff = 2.0
        for _ in range(max_retries):
            result = self.generate_story(user_preferences, selected_prompts)
            if result.get('success'):
                return result
            last_result = result
            time.sleep(backoff)
            backoff *= 2
        return last_result
