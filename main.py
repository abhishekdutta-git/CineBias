# Install dependencies
!pip install transformers

from transformers import pipeline

# Load sentiment model
sentiment = pipeline("sentiment-analysis")

# Sample dialogues (replace later if you want)
dialogues = [
    "He is just a poor servant, he cannot dream big.",
    "She belongs to a rich family and deserves respect.",
    "These people from slums are always criminals.",
    "Hard work matters more than background."
]

# Bias keyword lists
low_class_words = ["poor", "servant", "slum", "labour"]
high_class_words = ["rich", "elite", "wealthy"]

def detect_bias(text):
    sentiment_result = sentiment(text)[0]
    
    score = 0
    for word in low_class_words:
        if word in text.lower():
            score -= 1
    for word in high_class_words:
        if word in text.lower():
            score += 1
    
    return {
        "text": text,
        "sentiment": sentiment_result,
        "bias_score": score
    }

# Run analysis
results = [detect_bias(d) for d in dialogues]

for r in results:
    print("Text:", r["text"])
    print("Sentiment:", r["sentiment"]["label"], f"({r['sentiment']['score']:.2f})")
    print("Bias Score:", r["bias_score"])
    print("-"*50)
