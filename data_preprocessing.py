"""
Data preprocessing module for the Personalized Story Generator project.
Handles cleaning and preparing survey dataset for ML model training.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import config


class DataPreprocessor:
    """Handles data preprocessing for user preferences and writing prompts."""
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.feature_columns = ['genre', 'mood', 'character_type', 'age_group', 'story_length', 'preferred_theme']
        
    def load_survey_data(self, file_path):
        """Load survey data from CSV file."""
        try:
            df = pd.read_csv(file_path)
            print(f"Loaded survey data: {df.shape[0]} rows, {df.shape[1]} columns")
            return df
        except FileNotFoundError:
            print(f"Error: Survey data file not found at {file_path}")
            return None
        except Exception as e:
            print(f"Error loading survey data: {e}")
            return None
    
    def load_writing_prompts(self, dataset_name):
        """Load writing prompts dataset from HuggingFace."""
        try:
            from datasets import load_dataset
            dataset = load_dataset(dataset_name)
            
            # Convert to pandas DataFrame
            prompts_df = pd.DataFrame(dataset['train'])
            print(f"Loaded writing prompts: {prompts_df.shape[0]} prompts")
            return prompts_df
        except Exception as e:
            print(f"Error loading writing prompts dataset: {e}")
            print("Creating fallback prompts...")
            # Create fallback prompts
            fallback_prompts = [
                {"prompt": "A magical cat discovers it can speak to humans and must save its village from an ancient curse."},
                {"prompt": "In a whimsical forest, a talking cat becomes the unlikely hero of a fairy tale adventure."},
                {"prompt": "A robot learns to dream and embarks on a journey to find its creator."},
                {"prompt": "A princess discovers she has the power to control time and must prevent a war."},
                {"prompt": "A vampire falls in love with a human and must choose between love and immortality."},
                {"prompt": "An explorer finds a hidden city that exists in a parallel dimension."},
                {"prompt": "A detective must solve a crime that seems impossible because the victim is still alive."},
                {"prompt": "A wizard's spell goes wrong and creates a world where magic is forbidden."},
                {"prompt": "A space explorer discovers an alien civilization that has been watching Earth for centuries."},
                {"prompt": "A ghost must help a living person solve their own murder mystery."}
            ]
            prompts_df = pd.DataFrame(fallback_prompts)
            print(f"Created fallback prompts: {prompts_df.shape[0]} prompts")
            return prompts_df
    
    def clean_survey_data(self, df):
        """Clean and preprocess survey data."""
        if df is None:
            return None
            
        # Remove duplicates
        df = df.drop_duplicates()
        
        # Handle missing values
        df = df.dropna()
        
        # Ensure rating is numeric
        df['rating'] = pd.to_numeric(df['rating'], errors='coerce')
        df = df.dropna(subset=['rating'])
        
        print(f"Cleaned survey data: {df.shape[0]} rows remaining")
        return df
    
    def encode_categorical_features(self, df, fit=True):
        """Encode categorical features using LabelEncoder."""
        if df is None:
            return None
            
        df_encoded = df.copy()
        
        for column in self.feature_columns:
            if column in df_encoded.columns:
                if fit:
                    le = LabelEncoder()
                    df_encoded[column] = le.fit_transform(df_encoded[column])
                    self.label_encoders[column] = le
                else:
                    if column in self.label_encoders:
                        # Handle unseen categories
                        le = self.label_encoders[column]
                        df_encoded[column] = df_encoded[column].map(
                            lambda x: le.transform([x])[0] if x in le.classes_ else -1
                        )
        
        return df_encoded
    
    def prepare_features(self, df, fit=True):
        """Prepare features for ML model training."""
        if df is None:
            return None, None
            
        # Encode categorical features
        df_encoded = self.encode_categorical_features(df, fit=fit)
        
        # Separate features and target
        X = df_encoded[self.feature_columns]
        y = df_encoded['rating'] if 'rating' in df_encoded.columns else None
        
        # Scale features
        if fit:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        
        return X_scaled, y
    
    def split_data(self, X, y, test_size=0.2, random_state=42):
        """Split data into training and testing sets."""
        if X is None or y is None:
            return None, None, None, None
            
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=None
        )
        
        print(f"Data split - Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")
        return X_train, X_test, y_train, y_test
    
    def preprocess_user_input(self, user_preferences):
        """Preprocess user input for prediction."""
        # Convert user input to DataFrame
        user_df = pd.DataFrame([user_preferences])
        
        # Encode categorical features (without fitting)
        user_encoded = self.encode_categorical_features(user_df, fit=False)
        
        # Prepare features
        X_user = user_encoded[self.feature_columns]
        X_user_scaled = self.scaler.transform(X_user)
        
        return X_user_scaled
    
    def get_feature_names(self):
        """Get feature names for interpretation."""
        return self.feature_columns
    
    def get_encoder_classes(self, feature_name):
        """Get classes for a specific feature encoder."""
        if feature_name in self.label_encoders:
            return self.label_encoders[feature_name].classes_
        return None


def main():
    """Test the data preprocessing pipeline."""
    preprocessor = DataPreprocessor()
    
    # Load and preprocess survey data
    survey_df = preprocessor.load_survey_data(config.SURVEY_DATASET_PATH)
    if survey_df is not None:
        survey_df = preprocessor.clean_survey_data(survey_df)
        X, y = preprocessor.prepare_features(survey_df, fit=True)
        
        if X is not None and y is not None:
            X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)
            print("Data preprocessing completed successfully!")
            
            # Test user input preprocessing
            user_input = {
                'genre': 'Fantasy',
                'mood': 'Whimsical',
                'character_type': 'Talking Cat',
                'age_group': 'Young Adult',
                'story_length': 'Short',
                'preferred_theme': 'Magic'
            }
            
            X_user = preprocessor.preprocess_user_input(user_input)
            print(f"User input preprocessed: {X_user.shape}")


if __name__ == "__main__":
    main()
