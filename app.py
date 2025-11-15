import os
import streamlit as st
from datetime import datetime
from dotenv import load_dotenv
load_dotenv()

from data_preprocessing import DataPreprocessor
from ml_model import PreferenceAnalyzer
from story_generator import StoryGenerator
import config

# ------------------ Helper Functions ------------------

def initialize_session_state():
    """Initialize session state variables."""
    default_keys = {
        'preprocessor': None,
        'analyzer': None,
        'story_generator': None,
        'prompts_df': None,
        'survey_df': None,
        'model_trained': False,
        'api_key': None,
        'last_story': None
    }
    for key, value in default_keys.items():
        if key not in st.session_state:
            st.session_state[key] = value

def load_data():
    if st.session_state.preprocessor is None:
        st.session_state.preprocessor = DataPreprocessor()
    with st.spinner("Loading and preprocessing survey data..."):
        st.session_state.survey_df = st.session_state.preprocessor.load_survey_data(config.SURVEY_DATASET_PATH)
        if st.session_state.survey_df is not None:
            st.session_state.survey_df = st.session_state.preprocessor.clean_survey_data(st.session_state.survey_df)
    with st.spinner("Loading prompts..."):
        st.session_state.prompts_df = st.session_state.preprocessor.load_writing_prompts(config.WRITING_PROMPTS_DATASET)
        if st.session_state.prompts_df is not None:
            st.session_state.prompts_df.columns = st.session_state.prompts_df.columns.str.strip().str.lower()
    st.success("✅ Data and prompts loaded successfully!")

def train_model():
    if st.session_state.preprocessor is None or st.session_state.survey_df is None:
        st.error("Please load data first!")
        return
    if not st.session_state.model_trained:
        with st.spinner("Training ML model..."):
            X, y = st.session_state.preprocessor.prepare_features(st.session_state.survey_df, fit=True)
            if X is not None and y is not None:
                st.session_state.analyzer = PreferenceAnalyzer(n_clusters=config.N_CLUSTERS, random_state=config.RANDOM_STATE)
                cluster_labels, silhouette_score = st.session_state.analyzer.fit_clustering(X)
                if cluster_labels is not None:
                    st.session_state.analyzer.fit_classification(X, y)
                    st.session_state.model_trained = True
                    st.success(f"✅ Model trained successfully! Silhouette Score: {silhouette_score:.3f}")
                else:
                    st.error("Failed to train clustering model")
            else:
                st.error("Failed to prepare features for training")

def setup_story_generator(api_key=None, model_name="gemini-2.0-flash"):
    if st.session_state.story_generator is None:
        api_key = api_key or st.session_state.get('api_key', config.GEMINI_API_KEY)
        st.session_state.story_generator = StoryGenerator(api_key=api_key, model_name=model_name)

def generate_prompt_from_preferences(preferences: dict) -> str:
    return (
        f"A {preferences['age_group'].lower()} {preferences['character_type'].lower()} "
        f"experiences a {preferences['mood'].lower()} {preferences['genre'].lower()} story "
        f"that is {preferences['story_length'].lower()} in length and ends {preferences['ending_style'].lower()}."
    )

# ------------------ Main App ------------------

def main():
    st.set_page_config(page_title="Personalized Story Generator", page_icon="📚", layout="wide", initial_sidebar_state="expanded")
    initialize_session_state()

    # Header
    st.markdown("""
    <div style="background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
                padding: 2rem; border-radius: 10px; text-align: center; color: white;">
        <h1>📚 Personalized Story Generator</h1>
        <p>Create magical stories tailored to your preferences using advanced AI and Machine Learning</p>
    </div>
    """, unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.markdown("### ⚙️ Configuration")
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or config.GEMINI_API_KEY
        default_model = "gemini-2.0-flash"

        if api_key and api_key not in ("", "YOUR_NEW_API_KEY_HERE"):
            if not st.session_state.get('api_key') or st.session_state.get('api_key') != api_key:
                st.session_state.api_key = api_key
                setup_story_generator(api_key, model_name=default_model)
            st.success("✅ AI Ready")

        if st.button("🔄 Refresh Story Generator"):
            for key in list(st.session_state.keys()):
                if key not in ["api_key"]:
                    del st.session_state[key]
            st.session_state.story_generator = StoryGenerator(api_key, model_name=default_model)
            st.success("✨ Story generator refreshed!")
            st.experimental_rerun()

        st.markdown("---")
        st.markdown("### 📊 Data Management")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("📥 Load Data"):
                load_data()
        with col2:
            if st.button("🧠 Train Model"):
                train_model()

        st.markdown("---")
        st.markdown("### 🔍 System Status")
        st.markdown(f"**Data:** {'✅ Loaded' if st.session_state.survey_df is not None else '❌ Not Loaded'}")
        st.markdown(f"**Model:** {'✅ Trained' if st.session_state.model_trained else '❌ Not Trained'}")
        api_ready = st.session_state.story_generator and st.session_state.story_generator.is_initialized
        st.markdown(f"**API:** {'✅ Ready' if api_ready else '❌ Not Ready'}")

    # Story generator section
    st.markdown("## 🎯 Generate Your Personalized Story")
    if not st.session_state.model_trained:
        st.warning("⚠️ Please load data and train the model first using the sidebar")
    elif not (st.session_state.story_generator and st.session_state.story_generator.is_initialized):
        st.warning("⚠️ Please refresh the story generator using the sidebar")
    else:
        col1, col2 = st.columns(2)
        with col1:
            genre = st.selectbox("📖 Genre", ["None","Fantasy","Sci-Fi","Romance","Horror","Adventure","Mystery"])
            mood = st.selectbox("😊 Mood", ["None","Whimsical","Serious","Happy","Dark","Exciting","Suspenseful"])
            character_type = st.selectbox("👤 Character Type",
                ["None","Brave Knight","Time Traveler","Alien Explorer","Detective","Robot Companion","Young Wizard","Runaway Princess","Ghost Storyteller"])
        with col2:
            age_group = st.selectbox("👶 Age Group", ["None","Teen","Young Adult","Adult"], index=1)
            story_length = st.selectbox("📏 Story Length", ["None","Short","Medium","Long"])
            ending_style = st.selectbox("🏁 Ending Style", ["None","Happy","Bittersweet","Tragic","Cliffhanger","Open-ended","Surprising twist"])

        st.markdown("### 💡 Choose or Enter a Story Prompt")
        default_prompts = ["None",
            "A brave knight sets out on a magical quest.",
            "An alien explorer lands on a mysterious planet.",
            "A young wizard discovers a hidden power.",
            "A detective must solve a puzzling mystery.",
            "A runaway princess finds her destiny.",
            "An AI robot learns what it means to dream",
            "A cat who becomes the mayor of a small town",
            "A detective wakes up inside his own case file",
            "Two strangers meet during a storm and change each other’s lives"
        ]
        dataset_prompts = []
        if st.session_state.prompts_df is not None and not st.session_state.prompts_df.empty:
            if 'prompt' in st.session_state.prompts_df.columns:
                dataset_prompts = st.session_state.prompts_df["prompt"].dropna().tolist()[:5]
        all_prompts = default_prompts + dataset_prompts + ["✍️ Write your own"]
        selected_prompt = st.selectbox("Select a prompt:", all_prompts)
        custom_prompt = ""
        if selected_prompt == "✍️ Write your own":
            custom_prompt = st.text_area("Write your own prompt:", placeholder="Once upon a time...")
        final_prompt = custom_prompt if custom_prompt.strip() else selected_prompt

        if st.button("🎨 Generate Story", use_container_width=True):
            user_preferences = {
                'genre': genre,
                'mood': mood,
                'character_type': character_type,
                'age_group': age_group,
                'story_length': story_length,
                'ending_style': ending_style
            }
            missing = [k for k, v in user_preferences.items() if v == "None"]
            if selected_prompt == "None" and missing:
                st.error("⚠️ Missing: " + ", ".join(missing))
                return
            if final_prompt.strip() == "":
                final_prompt = generate_prompt_from_preferences(user_preferences)

            with st.spinner("Generating your personalized story..."):
                result = st.session_state.story_generator.generate_story_with_retry(user_preferences, [final_prompt])

            if result['success']:
                st.success("🎉 Story Generated Successfully!")
                story_placeholder = st.empty()
                st.session_state.last_story = result['story']
                story_placeholder.markdown(
                    f"<div style='background:#f8f9fa;padding:1rem;border-radius:10px;'>{result['story'].replace(chr(10),'<br>')}</div>",
                    unsafe_allow_html=True
                )

                col1, col2, col3 = st.columns(3)
                col1.metric("Words", result['word_count'])
                col2.metric("Genre", user_preferences['genre'])
                col3.metric("Mood", user_preferences['mood'])

                col_download, col_clear = st.columns([1,1])
                with col_download:
                    st.download_button(
                        label="💾 Download Your Story",
                        data=result["story"],
                        file_name=f"story_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                        mime="text/plain",
                        use_container_width=True
                    )
                with col_clear:
                    if st.button("🗑 Clear Story"):
                        story_placeholder.empty()
                        st.session_state.last_story = None
                        st.success("🧹 Story cleared from the screen!")
            else:
                st.error(f"❌ Failed to generate story: {result['error']}")

if __name__ == "__main__":
    main()
