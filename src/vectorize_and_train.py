from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
import pandas as pd

data = pd.read_csv("data/expanded_news_dataset.csv")
text = data['text']

data.head()

vec_bow = CountVectorizer(max_features=10000, ngram_range=(1, 2))
X_bow = vec_bow.fit_transform(data["no_punctuation"])

vec_tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X_tfidf = vec_tfidf.fit_transform(data["no_punctuation"])

X_bow

X_tfidf