"""
ML model module for the Personalized Story Generator project.
Handles clustering and classification of user preferences.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import silhouette_score, classification_report
import joblib
import config


class PreferenceAnalyzer:
    """Analyzes user preferences using clustering and classification."""
    
    def __init__(self, n_clusters=5, random_state=42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
        self.classifier = RandomForestRegressor(n_estimators=100, random_state=random_state)
        self.cluster_centers_ = None
        self.cluster_labels_ = None
        self.is_trained = False
        
    def fit_clustering(self, X):
        """Fit K-means clustering on user preferences."""
        try:
            self.kmeans.fit(X)
            self.cluster_centers_ = self.kmeans.cluster_centers_
            self.cluster_labels_ = self.kmeans.labels_
            
            # Calculate silhouette score
            silhouette_avg = silhouette_score(X, self.cluster_labels_)
            print(f"Clustering completed. Silhouette Score: {silhouette_avg:.3f}")
            
            return self.cluster_labels_, silhouette_avg
        except Exception as e:
            print(f"Error in clustering: {e}")
            return None, None
    
    def fit_classification(self, X, y):
        """Fit Random Forest classifier for rating prediction."""
        try:
            self.classifier.fit(X, y)
            self.is_trained = True
            
            # Calculate feature importance
            feature_importance = self.classifier.feature_importances_
            print("Classification model trained successfully!")
            print(f"Feature importance: {feature_importance}")
            
            return True
        except Exception as e:
            print(f"Error in classification: {e}")
            return False
    
    def predict_cluster(self, X):
        """Predict cluster for new user preferences."""
        if self.cluster_centers_ is None:
            print("Model not trained yet!")
            return None
            
        try:
            cluster_pred = self.kmeans.predict(X)
            return cluster_pred[0] if len(cluster_pred) == 1 else cluster_pred
        except Exception as e:
            print(f"Error in cluster prediction: {e}")
            return None
    
    def predict_rating(self, X):
        """Predict rating for new user preferences."""
        if not self.is_trained:
            print("Model not trained yet!")
            return None
            
        try:
            rating_pred = self.classifier.predict(X)
            return rating_pred[0] if len(rating_pred) == 1 else rating_pred
        except Exception as e:
            print(f"Error in rating prediction: {e}")
            return None
    
    def get_cluster_characteristics(self, X, cluster_labels, feature_names):
        """Analyze characteristics of each cluster."""
        cluster_analysis = {}
        
        for cluster_id in range(self.n_clusters):
            cluster_mask = cluster_labels == cluster_id
            cluster_data = X[cluster_mask]
            
            if len(cluster_data) > 0:
                cluster_analysis[cluster_id] = {
                    'size': len(cluster_data),
                    'center': self.cluster_centers_[cluster_id],
                    'avg_rating': np.mean(cluster_data) if len(cluster_data) > 0 else 0
                }
        
        return cluster_analysis
    
    def find_similar_users(self, user_preferences, X, cluster_labels, top_k=5):
        """Find users with similar preferences."""
        user_cluster = self.predict_cluster(user_preferences)
        if user_cluster is None:
            return None
            
        # Find users in the same cluster
        same_cluster_mask = cluster_labels == user_cluster
        similar_users = np.where(same_cluster_mask)[0]
        
        if len(similar_users) > top_k:
            # Calculate distances to find most similar
            user_center = user_preferences[0]
            cluster_data = X[same_cluster_mask]
            distances = np.linalg.norm(cluster_data - user_center, axis=1)
            top_indices = np.argsort(distances)[:top_k]
            similar_users = similar_users[top_indices]
        
        return similar_users
    
    def save_model(self, filepath):
        """Save the trained model."""
        try:
            model_data = {
                'kmeans': self.kmeans,
                'classifier': self.classifier,
                'cluster_centers_': self.cluster_centers_,
                'cluster_labels_': self.cluster_labels_,
                'is_trained': self.is_trained,
                'n_clusters': self.n_clusters,
                'random_state': self.random_state
            }
            joblib.dump(model_data, filepath)
            print(f"Model saved to {filepath}")
            return True
        except Exception as e:
            print(f"Error saving model: {e}")
            return False
    
    def load_model(self, filepath):
        """Load a trained model."""
        try:
            model_data = joblib.load(filepath)
            self.kmeans = model_data['kmeans']
            self.classifier = model_data['classifier']
            self.cluster_centers_ = model_data['cluster_centers_']
            self.cluster_labels_ = model_data['cluster_labels_']
            self.is_trained = model_data['is_trained']
            self.n_clusters = model_data['n_clusters']
            self.random_state = model_data['random_state']
            print(f"Model loaded from {filepath}")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False


class PromptMatcher:
    """Matches user preferences with appropriate writing prompts."""
    
    def __init__(self, prompts_df):
        self.prompts_df = prompts_df
        self.genre_keywords = {
            'Fantasy': ['magic', 'fantasy', 'dragon', 'wizard', 'fairy', 'enchanted', 'mythical'],
            'Sci-Fi': ['space', 'future', 'robot', 'ai', 'technology', 'sci-fi', 'alien'],
            'Romance': ['love', 'romance', 'heart', 'passion', 'relationship', 'couple'],
            'Horror': ['horror', 'scary', 'ghost', 'monster', 'dark', 'fear', 'nightmare'],
            'Adventure': ['adventure', 'journey', 'explore', 'treasure', 'quest', 'hero'],
            'Mystery': ['mystery', 'detective', 'crime', 'solve', 'clue', 'investigation']
        }
        
        self.mood_keywords = {
            'Whimsical': ['whimsical', 'magical', 'playful', 'charming', 'delightful'],
            'Serious': ['serious', 'dramatic', 'intense', 'profound', 'weighty'],
            'Happy': ['happy', 'joyful', 'cheerful', 'bright', 'uplifting'],
            'Dark': ['dark', 'gloomy', 'melancholic', 'somber', 'bleak'],
            'Exciting': ['exciting', 'thrilling', 'adrenaline', 'action', 'dynamic'],
            'Suspenseful': ['suspenseful', 'tense', 'nail-biting', 'edge-of-seat'],
            'Magical': ['magical', 'enchanting', 'mystical', 'wondrous', 'spellbinding'],
            'Thoughtful': ['thoughtful', 'contemplative', 'philosophical', 'deep'],
            'Optimistic': ['optimistic', 'hopeful', 'positive', 'inspiring'],
            'Dystopian': ['dystopian', 'bleak', 'oppressive', 'dark future']
        }
    
    def find_matching_prompts(self, genre, mood, character_type, top_k=3):
        """Find writing prompts that match user preferences."""
        if self.prompts_df is None:
            return []
        
        try:
            # Get relevant keywords
            genre_words = self.genre_keywords.get(genre, [])
            mood_words = self.mood_keywords.get(mood, [])
            character_words = [character_type.lower()]
            
            # Combine all keywords
            all_keywords = genre_words + mood_words + character_words
            
            # Score prompts based on keyword matches
            prompt_scores = []
            
            for idx, row in self.prompts_df.iterrows():
                score = 0
                prompt_text = str(row.get('prompt', '')).lower()
                
                # Check for keyword matches
                for keyword in all_keywords:
                    if keyword.lower() in prompt_text:
                        score += 1
                
                # Bonus for exact genre matches
                if genre.lower() in prompt_text:
                    score += 2
                
                # Bonus for mood matches
                if mood.lower() in prompt_text:
                    score += 2
                
                prompt_scores.append((idx, score, row))
            
            # Sort by score and return top matches
            prompt_scores.sort(key=lambda x: x[1], reverse=True)
            top_prompts = [item[2] for item in prompt_scores[:top_k] if item[1] > 0]
            
            return top_prompts
            
        except Exception as e:
            print(f"Error finding matching prompts: {e}")
            return []
    
    def get_prompt_text(self, prompt_row):
        """Extract text from prompt row."""
        if isinstance(prompt_row, dict):
            return prompt_row.get('prompt', '')
        elif hasattr(prompt_row, 'prompt'):
            return prompt_row.prompt
        else:
            return str(prompt_row)


def main():
    """Test the ML model pipeline."""
    from data_preprocessing import DataPreprocessor
    
    # Load and preprocess data
    preprocessor = DataPreprocessor()
    survey_df = preprocessor.load_survey_data(config.SURVEY_DATASET_PATH)
    
    if survey_df is not None:
        survey_df = preprocessor.clean_survey_data(survey_df)
        X, y = preprocessor.prepare_features(survey_df, fit=True)
        
        if X is not None and y is not None:
            # Initialize analyzer
            analyzer = PreferenceAnalyzer(n_clusters=config.N_CLUSTERS, random_state=config.RANDOM_STATE)
            
            # Fit clustering
            cluster_labels, silhouette_score = analyzer.fit_clustering(X)
            
            if cluster_labels is not None:
                # Fit classification
                analyzer.fit_classification(X, y)
                
                # Test with user input
                user_input = {
                    'genre': 'Fantasy',
                    'mood': 'Whimsical',
                    'character_type': 'Talking Cat',
                    'age_group': 'Young Adult',
                    'story_length': 'Short',
                    'preferred_theme': 'Magic'
                }
                
                X_user = preprocessor.preprocess_user_input(user_input)
                predicted_cluster = analyzer.predict_cluster(X_user)
                predicted_rating = analyzer.predict_rating(X_user)
                
                print(f"User cluster prediction: {predicted_cluster}")
                print(f"User rating prediction: {predicted_rating}")
                
                # Test prompt matching
                prompts_df = preprocessor.load_writing_prompts(config.WRITING_PROMPTS_DATASET)
                if prompts_df is not None:
                    matcher = PromptMatcher(prompts_df)
                    matching_prompts = matcher.find_matching_prompts(
                        user_input['genre'], 
                        user_input['mood'], 
                        user_input['character_type']
                    )
                    print(f"Found {len(matching_prompts)} matching prompts")


if __name__ == "__main__":
    main()
