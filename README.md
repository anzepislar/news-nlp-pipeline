# 🧠 News NLP Pipeline — End-to-End Text Classification Project

This project demonstrates a complete, real-world NLP workflow using Python.  
It was originally implemented in Google Colab, then structured into a clean project form.

The goal is to classify short AI-related news snippets into four categories:

- **tech**
- **business**
- **research**
- **health**

This mirrors the same workflow used in applied NLP engineering roles.

---

## 🚀 Features Implemented

### **1. Text Preprocessing**
Applied to `text` column to create `clean_text`:
- Lowercasing  
- Remove punctuation  
- Remove HTML  
- Normalize whitespace  
- Tokenization (spaCy)
- Stopword removal  
- Lemmatization  

Result: ML-ready clean text.

---

### **2. Sentiment Analysis**
Two methods:
- **VADER** (rule-based)
- **HuggingFace Transformers** (model-based)

Added columns:
- `vader_score`
- `vader_label`
- `hf_sent_label`
- `hf_sent_score`

---

### **3. Vectorization (TF-IDF)**
Converted `clean_text` into a TF-IDF feature matrix using:

```python
TfidfVectorizer(max_features=5000, ngram_range=(1, 2))