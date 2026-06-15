# 📚 Text Summarizer & Keyword Extractor

A simple NLP-powered Streamlit app that extracts keywords and generates a summary from any paragraph of text.

## Features
- **Keyword Extraction** — finds the 5 most frequent meaningful words
- **Text Summarization** — scores and selects the 2 most relevant sentences

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/text-summarizer.git
cd text-summarizer
pip install -r requirements.txt
streamlit run app.py
```

## How It Works
1. Input any paragraph of text
2. Click **Process**
3. The app tokenizes and removes stopwords, then ranks words by frequency
4. Top keywords are displayed, and sentences are scored based on keyword frequency
5. The 2 highest-scoring sentences are returned as the summary (in original order)
