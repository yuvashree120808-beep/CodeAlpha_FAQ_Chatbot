# CodeAlpha FAQ Chatbot

**Internship task:** Task 2 – Chatbot for FAQs

A web-based FAQ chatbot that answers questions about the CodeAlpha AI internship.

## How this project meets the task requirements

1. **Collect FAQs:** `faqs.json` contains questions and answers based on the supplied CodeAlpha internship instructions.
2. **NLP preprocessing:** `app.py` uses NLTK to clean text, tokenize it, remove stop words, and stem words.
3. **Find the most similar FAQ:** Scikit-learn's `TfidfVectorizer` converts FAQ questions into vectors, and cosine similarity selects the closest match.
4. **Display the answer:** Flask sends the best matching answer to the chat interface.
5. **Chat UI:** `templates/index.html` provides a simple chat interface.

## Project files

- `app.py` – Flask application, NLTK preprocessing, and cosine-similarity matching.
- `faqs.json` – FAQ questions and answers.
- `requirements.txt` – Python dependencies.
- `templates/index.html` – Chatbot user interface.

## Run locally

Python 3.9 or later is recommended.

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Start the app:

   ```bash
   python app.py
   ```

3. Open `http://127.0.0.1:5000` in your browser.

No NLTK corpus download is needed; the project uses NLTK's built-in tokenizer and stemmer with a small local stop-word list.

## GitHub

Create a repository named `CodeAlpha_FAQ_Chatbot` and upload all four project files/folders while preserving the `templates` folder structure.

**Important:** GitHub stores the source code. This Flask project needs a Python hosting service to run online; it does not run directly on GitHub Pages.
