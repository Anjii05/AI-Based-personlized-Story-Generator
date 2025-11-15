# 📚 Personalized Story Generator

A comprehensive ML + Gen AI project that generates personalized stories based on user preferences using machine learning clustering/classification and Google Gemini AI.

## 🎯 Project Overview

This project combines the power of Machine Learning and Generative AI to create a personalized story generation system. It analyzes user preferences through ML models and generates custom stories using Google's Gemini AI.

### Key Features

- **ML Analysis**: Uses K-means clustering and Random Forest classification to analyze user preferences
- **Prompt Matching**: Intelligently matches user preferences with relevant writing prompts from a large dataset
- **AI Generation**: Leverages Google Gemini AI to generate personalized, high-quality stories
- **Interactive UI**: Beautiful Streamlit interface for seamless user interaction
- **Data Visualization**: Comprehensive analytics and insights into user preferences and model performance

## 🏗️ Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   User Input    │───▶│  Data Preprocessing │───▶│   ML Analysis   │
│ (Preferences)   │    │   & Cleaning     │    │ (Clustering)    │
└─────────────────┘    └──────────────────┘    └─────────────────┘
                                                         │
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│  Generated      │◀───│  Gemini AI       │◀───│  Prompt         │
│  Story          │    │  Generation      │    │  Matching       │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- Google Gemini API key (get from [Google AI Studio](https://makersuite.google.com/app/apikey))

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd personalized-story-generator
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure API key**
   - Open `config.py`
   - Replace `"your_gemini_api_key_here"` with your actual Gemini API key
   - Or use the API key input in the Streamlit app

4. **Run the application**
   ```bash
   streamlit run app.py
   ```

5. **Open your browser**
   - Navigate to `http://localhost:8501`
   - Follow the setup instructions in the sidebar

## 📁 Project Structure

```
personalized-story-generator/
├── app.py                     # Main Streamlit application
├── config.py                  # Configuration settings
├── data_preprocessing.py      # Data cleaning and preparation
├── ml_model.py               # ML clustering and classification
├── story_generator.py        # Gemini AI integration
├── requirements.txt          # Python dependencies
├── README.md                 # This file
└── data/
    └── survey_preferences.csv # Example survey dataset
```

## 🔧 Module Details

### 1. Data Preprocessing (`data_preprocessing.py`)

Handles data cleaning and preparation for ML model training:

- **Data Loading**: Loads survey data and writing prompts from HuggingFace
- **Data Cleaning**: Removes duplicates, handles missing values
- **Feature Encoding**: Converts categorical features to numerical
- **Feature Scaling**: Standardizes features for ML algorithms

**Key Classes:**
- `DataPreprocessor`: Main preprocessing pipeline

### 2. ML Model (`ml_model.py`)

Implements machine learning algorithms for preference analysis:

- **Clustering**: K-means clustering to group similar user preferences
- **Classification**: Random Forest for rating prediction
- **Prompt Matching**: Intelligent matching of user preferences with writing prompts

**Key Classes:**
- `PreferenceAnalyzer`: ML model training and prediction
- `PromptMatcher`: Writing prompt matching logic

### 3. Story Generator (`story_generator.py`)

Integrates with Google Gemini AI for story generation:

- **API Integration**: Seamless connection with Gemini API
- **Prompt Engineering**: Creates structured prompts for story generation
- **Story Generation**: Generates personalized stories based on user preferences
- **Error Handling**: Robust error handling and retry logic

**Key Classes:**
- `StoryGenerator`: Main story generation interface

### 4. Main Application (`app.py`)

Streamlit-based user interface:

- **Interactive Forms**: User preference input forms
- **Data Visualization**: Charts and analytics
- **Model Insights**: ML model performance and analysis
- **Story Display**: Generated story presentation and download

## 📊 Data Format

### Survey Dataset (`data/survey_preferences.csv`)

The example dataset includes the following columns:

| Column | Type | Description |
|--------|------|-------------|
| user_id | int | Unique user identifier |
| genre | str | Story genre (Fantasy, Sci-Fi, Romance, etc.) |
| mood | str | Story mood (Whimsical, Serious, Happy, etc.) |
| character_type | str | Main character type |
| age_group | str | Target age group |
| story_length | str | Preferred story length |
| preferred_theme | str | Main theme preference |
| rating | float | User rating (1-5) |

## 🎮 Usage Guide

### 1. Initial Setup

1. **Load Data**: Click "Load Data" in the sidebar to load survey data and writing prompts
2. **Train Model**: Click "Train Model" to train the ML algorithms
3. **Set API Key**: Enter your Gemini API key in the sidebar

### 2. Generate Stories

1. **Enter Preferences**: Fill in your story preferences in the main form
   - Genre: Choose from Fantasy, Sci-Fi, Romance, Horror, Adventure, Mystery
   - Mood: Select the desired mood/tone
   - Character Type: Describe your main character
   - Age Group: Target audience
   - Story Length: Short, Medium, or Long
   - Preferred Theme: Main theme focus

2. **Generate**: Click "Generate Story" to create your personalized story

3. **Download**: Save your generated story as a text file

### 3. Explore Analytics

- **Data Analysis Tab**: View survey data statistics and visualizations
- **Model Insights Tab**: Explore ML model performance and cluster analysis

## 🔍 Example Workflow

```python
# Example user input
user_preferences = {
    'genre': 'Fantasy',
    'mood': 'Whimsical',
    'character_type': 'Talking Cat',
    'age_group': 'Young Adult',
    'story_length': 'Short',
    'preferred_theme': 'Magic'
}

# ML model finds matching prompts and predicts preferences
# Gemini AI generates personalized story
# User receives custom story based on their preferences
```

## 🛠️ Configuration

### Environment Variables

You can set the Gemini API key as an environment variable:

```bash
export GEMINI_API_KEY="your_api_key_here"
```

### Model Parameters

Adjust model parameters in `config.py`:

```python
N_CLUSTERS = 5          # Number of clusters for K-means
RANDOM_STATE = 42       # Random seed for reproducibility
MAX_STORY_LENGTH = 1000 # Maximum story length for Gemini
TEMPERATURE = 0.8       # Creativity level for story generation
```

## 📈 Performance Metrics

The system provides several performance metrics:

- **Silhouette Score**: Measures clustering quality
- **Feature Importance**: Shows which preferences matter most
- **Cluster Analysis**: Groups users with similar preferences
- **Story Quality**: Word count and coherence metrics

## 🚨 Troubleshooting

### Common Issues

1. **API Key Error**
   - Ensure your Gemini API key is valid and active
   - Check if you have sufficient API quota

2. **Data Loading Issues**
   - Verify internet connection for HuggingFace dataset download
   - Check if survey data file exists in the correct location

3. **Model Training Errors**
   - Ensure data is properly loaded and preprocessed
   - Check for sufficient data points (minimum 10-15 samples)

4. **Story Generation Failures**
   - Verify API key is correctly set
   - Check internet connectivity
   - Try reducing story length or temperature

### Debug Mode

Run individual modules for debugging:

```bash
python data_preprocessing.py
python ml_model.py
python story_generator.py
```

## 🔮 Future Enhancements

- **Multi-language Support**: Generate stories in different languages
- **Advanced ML Models**: Implement deep learning models for better preference analysis
- **Story Templates**: Pre-defined story structures and templates
- **User Feedback Loop**: Learn from user ratings and feedback
- **Batch Processing**: Generate multiple stories at once
- **Audio Generation**: Convert stories to audio format

## 📝 License

This project is open source and available under the MIT License.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📞 Support

For support, please open an issue in the repository or contact the development team.

---

**Happy Storytelling! 📚✨**
