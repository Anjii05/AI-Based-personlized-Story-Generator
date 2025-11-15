"""
Command Line Interface for the Personalized Story Generator project.
Provides a simple CLI alternative to the Streamlit app.
"""

import argparse
import json
import sys
from data_preprocessing import DataPreprocessor
from ml_model import PreferenceAnalyzer, PromptMatcher
from story_generator import StoryGenerator
import config


def main():
    """Main CLI application."""
    parser = argparse.ArgumentParser(description="Personalized Story Generator CLI")
    parser.add_argument("--api-key", help="Gemini API key")
    parser.add_argument("--genre", default="Fantasy", help="Story genre")
    parser.add_argument("--mood", default="Whimsical", help="Story mood")
    parser.add_argument("--character", default="Talking Cat", help="Character type")
    parser.add_argument("--age-group", default="Young Adult", help="Target age group")
    parser.add_argument("--length", default="Short", help="Story length")
    parser.add_argument("--theme", default="Magic", help="Preferred theme")
    parser.add_argument("--output", help="Output file for generated story")
    parser.add_argument("--train-model", action="store_true", help="Train ML model")
    parser.add_argument("--show-analysis", action="store_true", help="Show data analysis")
    
    args = parser.parse_args()
    
    print("📚 Personalized Story Generator CLI")
    print("=" * 40)
    
    # Initialize components
    preprocessor = DataPreprocessor()
    analyzer = PreferenceAnalyzer(n_clusters=config.N_CLUSTERS, random_state=config.RANDOM_STATE)
    story_generator = StoryGenerator(args.api_key or config.GEMINI_API_KEY)
    
    # Load data
    print("\n📊 Loading data...")
    survey_df = preprocessor.load_survey_data(config.SURVEY_DATASET_PATH)
    if survey_df is None:
        print("❌ Failed to load survey data")
        return
    
    survey_df = preprocessor.clean_survey_data(survey_df)
    prompts_df = preprocessor.load_writing_prompts(config.WRITING_PROMPTS_DATASET)
    
    print(f"✅ Loaded {len(survey_df)} survey records")
    if prompts_df is not None:
        print(f"✅ Loaded {len(prompts_df)} writing prompts")
    
    # Train model if requested
    if args.train_model:
        print("\n🤖 Training ML model...")
        X, y = preprocessor.prepare_features(survey_df, fit=True)
        
        if X is not None and y is not None:
            cluster_labels, silhouette_score = analyzer.fit_clustering(X)
            if cluster_labels is not None:
                analyzer.fit_classification(X, y)
                print(f"✅ Model trained successfully! Silhouette Score: {silhouette_score:.3f}")
            else:
                print("❌ Failed to train clustering model")
                return
        else:
            print("❌ Failed to prepare features")
            return
    
    # Show analysis if requested
    if args.show_analysis:
        print("\n📈 Data Analysis")
        print("-" * 20)
        
        # Genre distribution
        genre_counts = survey_df['genre'].value_counts()
        print("\nGenre Distribution:")
        for genre, count in genre_counts.items():
            print(f"  {genre}: {count}")
        
        # Mood distribution
        mood_counts = survey_df['mood'].value_counts()
        print("\nMood Distribution:")
        for mood, count in mood_counts.items():
            print(f"  {mood}: {count}")
        
        # Rating statistics
        rating_stats = survey_df['rating'].describe()
        print(f"\nRating Statistics:")
        print(f"  Mean: {rating_stats['mean']:.2f}")
        print(f"  Std: {rating_stats['std']:.2f}")
        print(f"  Min: {rating_stats['min']:.2f}")
        print(f"  Max: {rating_stats['max']:.2f}")
    
    # Generate story
    if story_generator.is_initialized:
        print("\n🎨 Generating story...")
        
        user_preferences = {
            'genre': args.genre,
            'mood': args.mood,
            'character_type': args.character,
            'age_group': args.age_group,
            'story_length': args.length,
            'preferred_theme': args.theme
        }
        
        # Find matching prompts
        matching_prompts = []
        if prompts_df is not None:
            matcher = PromptMatcher(prompts_df)
            matching_prompts = matcher.find_matching_prompts(
                args.genre, args.mood, args.character
            )
            print(f"Found {len(matching_prompts)} matching prompts")
        
        # Generate story
        result = story_generator.generate_story(user_preferences, matching_prompts)
        
        if result['success']:
            print("\n✅ Story generated successfully!")
            print(f"📊 Word count: {result['word_count']}")
            print("\n" + "=" * 50)
            print("📖 YOUR PERSONALIZED STORY")
            print("=" * 50)
            print(result['story'])
            print("=" * 50)
            
            # Save to file if requested
            if args.output:
                saved_file = story_generator.save_story(result, args.output)
                if saved_file:
                    print(f"\n💾 Story saved to: {saved_file}")
        else:
            print(f"❌ Failed to generate story: {result['error']}")
    else:
        print("❌ Gemini API not initialized. Please provide a valid API key.")
        print("Use --api-key argument or set GEMINI_API_KEY environment variable.")


if __name__ == "__main__":
    main()
