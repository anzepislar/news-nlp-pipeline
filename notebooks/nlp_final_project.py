import pandas as pd

data = pd.read_csv("data/expanded_news_dataset.csv")
text = data['text']

"""## Text preprocessing

Lowercasing
"""

data['lowercased'] = text.str.lower()

"""Removing punctuation"""

import re
data['no_punctuation'] = data['lowercased'].apply(lambda x: re.sub(r'[^\w\s]', '', x))

"""Tokenization"""

import nltk
nltk.download('punkt_tab')
from nltk import word_tokenize
data['tokenized'] = data['no_punctuation'].apply(word_tokenize)

"""Removing stopwords"""

from nltk.corpus import stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

data['no_stopwords'] = data['tokenized'].apply(lambda x: [word for word in x if word not in stop_words])

data.head()

"""Lemmatization"""

from nltk.stem import WordNetLemmatizer
nltk.download('wordnet')
data['lemmatized'] = data['no_stopwords'].apply(lambda x: [nltk.stem.WordNetLemmatizer().lemmatize(word) for word in x])

data.head()

"""## POS Analysis"""

import spacy
nlp = spacy.load('en_core_web_sm')
# Need to be grouped by category
data_tech = data[data['category'] == 'tech']
data_business = data[data['category'] == 'business']
data_research = data[data['category'] == 'research']
data_health = data[data['category'] == 'health']

doc_tech = list(nlp.pipe(data_tech['text'].tolist()))
doc_business = list(nlp.pipe(data_business['text'].tolist()))
doc_research = list(nlp.pipe(data_research['text'].tolist()))
doc_health = list(nlp.pipe(data_research['text'].tolist()))

rows = []
for doc in doc_tech:
  for token in doc:
    rows.append({
        'text': token.text,
        'lemma': token.lemma_,
        'pos_tag': token.pos_,
    })

df_tech = pd.DataFrame(rows)
df_tech.groupby('pos_tag').count()

rows = []
for doc in doc_business:
  for token in doc:
    rows.append({
        'text': token.text,
        'lemma': token.lemma_,
        'pos_tag': token.pos_,
    })

df_business = pd.DataFrame(rows)
df_business.groupby('pos_tag').count()

rows = []
for doc in doc_research:
  for token in doc:
    rows.append({
        'text': token.text,
        'lemma': token.lemma_,
        'pos_tag': token.pos_,
    })

df_research = pd.DataFrame(rows)
df_research.groupby('pos_tag').count()

rows = []
for doc in doc_health:
  for token in doc:
    rows.append({
        'text': token.text,
        'lemma': token.lemma_,
        'pos_tag': token.pos_,
    })

df_health = pd.DataFrame(rows)
df_health.groupby('pos_tag').count()

"""## NER Analysis"""

rows = []
for doc in doc_tech:
  for ent in doc.ents:
    rows.append({
        'text': ent.text,
        'label': ent.label_,
    })

df_tech = pd.DataFrame(rows)
df_tech.groupby('label').count()

rows = []
for doc in doc_business:
  for ent in doc.ents:
    rows.append({
        'text': ent.text,
        'label': ent.label_,
    })

df_business = pd.DataFrame(rows)
df_business.groupby('label').count()

rows = []
for doc in doc_research:
  for ent in doc.ents:
    rows.append({
        'text': ent.text,
        'label': ent.label_,
    })

df_research = pd.DataFrame(rows)
df_research.groupby('label').count()

rows = []
for doc in doc_health:
  for ent in doc.ents:
    rows.append({
        'text': ent.text,
        'label': ent.label_,
    })

df_health = pd.DataFrame(rows)
df_health.groupby('label').count()

"""## Sentiment Analysis"""

from nltk.sentiment import SentimentIntensityAnalyzer
nltk.download('vader_lexicon')
sia = SentimentIntensityAnalyzer()

data['sentiment_score'] = data['text'].apply(lambda x: sia.polarity_scores(x)['compound'])

bins = [-1,-0.1, 0.1, 1]
names = ['Negative', 'Neutral', 'Positive']
data['vader_label'] = pd.cut(data['sentiment_score'], bins, labels=names)

data['vader_label']

"""Summerize by category"""

data_tech = data[data['category'] == 'tech']
data_business = data[data['category'] == 'business']
data_research = data[data['category'] == 'research']
data_health = data[data['category'] == 'health']

data_tech['vader_label'].value_counts()

data_business['vader_label'].value_counts()

data_health['vader_label'].value_counts()

data_research['vader_label'].value_counts()

"""## TF-IDF"""

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer

data.head()

vec_bow = CountVectorizer(max_features=10000, ngram_range=(1, 2))
X_bow = vec_bow.fit_transform(data["no_punctuation"])

vec_tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X_tfidf = vec_tfidf.fit_transform(data["no_punctuation"])

X_bow

X_tfidf

"""### Model"""

data.head()

y = data['category']
X = X_tfidf

"""Split the data"""

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.4,
    random_state=42,
    stratify=y
)

"""Train the model"""

from sklearn.linear_model import LogisticRegression
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

"""Metrics"""

from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))

