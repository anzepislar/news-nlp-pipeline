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