from flask import Flask, render_template, request, jsonify
import json
import re
from pathlib import Path

import nltk
from nltk.tokenize import wordpunct_tokenize
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent
stemmer = PorterStemmer()

# A small stop-word list keeps this project self-contained (no NLTK corpus download).
STOP_WORDS = {
    "a", "an", "the", "is", "are", "am", "i", "you", "we", "to", "of",
    "for", "in", "on", "do", "does", "how", "what", "my", "me", "can",
    "should", "it", "and", "or", "with", "about", "please", "tell", "your"
}

def preprocess(text):
    """Clean, tokenize, remove stop words, and stem text with NLTK."""
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", text.lower())
    tokens = wordpunct_tokenize(cleaned)
    return [stemmer.stem(token) for token in tokens
            if token not in STOP_WORDS and len(token) > 1]

def load_faqs():
    with open(BASE_DIR / "faqs.json", "r", encoding="utf-8") as file:
        return json.load(file)

faqs = load_faqs()
faq_questions = [item["question"] for item in faqs]

# TF-IDF converts FAQ questions into numerical vectors.
# Cosine similarity finds the closest FAQ to the user's question.
vectorizer = TfidfVectorizer(
    tokenizer=preprocess,
    token_pattern=None,
    lowercase=False,
    ngram_range=(1, 2)
)
faq_matrix = vectorizer.fit_transform(faq_questions)

def get_answer(user_question):
    if not user_question or not user_question.strip():
        return "Please type a question so I can help."

    user_vector = vectorizer.transform([user_question])
    scores = cosine_similarity(user_vector, faq_matrix)[0]
    best_index = scores.argmax()
    best_score = float(scores[best_index])

    if best_score < 0.12:
        return ("Sorry, I couldn't find a close match. Try asking about "
                "internship tasks, GitHub, LinkedIn, submission, or certificates.")

    return faqs[best_index]["answer"]

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    question = data.get("question", "")
    return jsonify({"answer": get_answer(question)})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
