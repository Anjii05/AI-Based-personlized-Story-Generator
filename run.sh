#!/bin/bash

# Personalized Story Generator - Run Script
echo "📚 Personalized Story Generator"
echo "================================"

# Check if Python is installed
if ! command -v python &> /dev/null; then
    echo "❌ Python is not installed or not in PATH"
    exit 1
fi

# Install dependencies if requirements.txt exists
if [ -f "requirements.txt" ]; then
    echo "📦 Installing dependencies..."
    pip install -r requirements.txt
fi

echo ""
echo "Choose an option:"
echo "1. Run Streamlit Web App"
echo "2. Run CLI App"
echo "3. Test Data Preprocessing"
echo "4. Test ML Model"
echo "5. Test Story Generator"
echo "6. Run All Tests"

read -p "Enter your choice (1-6): " choice

case $choice in
    1)
        echo "🚀 Starting Streamlit Web App..."
        streamlit run app.py
        ;;
    2)
        echo "🚀 Starting CLI App..."
        python cli_app.py --help
        echo ""
        echo "Example usage:"
        echo "python cli_app.py --api-key YOUR_API_KEY --genre Fantasy --mood Whimsical --character 'Talking Cat'"
        ;;
    3)
        echo "🧪 Testing Data Preprocessing..."
        python data_preprocessing.py
        ;;
    4)
        echo "🧪 Testing ML Model..."
        python ml_model.py
        ;;
    5)
        echo "🧪 Testing Story Generator..."
        python story_generator.py
        ;;
    6)
        echo "🧪 Running All Tests..."
        echo ""
        echo "1. Testing Data Preprocessing..."
        python data_preprocessing.py
        echo ""
        echo "2. Testing ML Model..."
        python ml_model.py
        echo ""
        echo "3. Testing Story Generator..."
        python story_generator.py
        ;;
    *)
        echo "❌ Invalid choice. Please run the script again."
        ;;
esac
