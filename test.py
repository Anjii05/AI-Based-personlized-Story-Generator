from story_generator import StoryGenerator

# Initialize your story generator with your API key
sg = StoryGenerator(api_key="AIzaSyACPAGXbOQP5WjwMUf0UUBjkIRP2CX1I5w")

# Check which model is actually initialized
print("Model used:", sg.model_name)
