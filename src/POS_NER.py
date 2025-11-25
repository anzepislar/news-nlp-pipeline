import spacy
nlp = spacy.load('en_core_web_sm')
import pandas as pd

data = pd.read_csv("data/expanded_news_dataset.csv")
text = data['text']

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