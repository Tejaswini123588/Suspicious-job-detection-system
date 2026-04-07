
# --------------------------------------------
# 📊 Suspicious Job Detection - Model Training
# --------------------------------------------

print("Starting model training...")

import pandas as pd
import re
import nltk
import pickle

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

# Download required resources (first time only)
nltk.download('stopwords')
nltk.download('wordnet')


# --------------------------------------------
# 📂 Load Dataset
# --------------------------------------------

df = pd.read_csv("Data/fake_job_postings.csv")

# Keep only necessary columns
df = df[['description', 'fraudulent']].dropna()


# --------------------------------------------
# ⚖️ Balance Dataset
# --------------------------------------------

fake_jobs = df[df['fraudulent'] == 1]
real_jobs = df[df['fraudulent'] == 0].sample(len(fake_jobs), random_state=42)

df = pd.concat([fake_jobs, real_jobs])


# --------------------------------------------
# 🧹 Text Cleaning
# --------------------------------------------

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9@.]', ' ', text)

    words = text.split()
    cleaned_words = [
        lemmatizer.lemmatize(word)
        for word in words if word not in stop_words
    ]

    return " ".join(cleaned_words)

df['cleaned_text'] = df['description'].apply(clean_text)


# --------------------------------------------
# 🔢 Convert Text to Features
# --------------------------------------------

vectorizer = TfidfVectorizer(max_features=4000, ngram_range=(1, 2))
X = vectorizer.fit_transform(df['cleaned_text'])
y = df['fraudulent']


# --------------------------------------------
# ✂️ Train-Test Split
# --------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# --------------------------------------------
# 🤖 Train Model
# --------------------------------------------

model = LogisticRegression(max_iter=3000, class_weight='balanced')
model.fit(X_train, y_train)


# --------------------------------------------
# 📊 Evaluate Model
# --------------------------------------------

y_pred = model.predict(X_test)

print("\nModel Performance:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))


# --------------------------------------------
# 💾 Save Model
# --------------------------------------------

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("\nModel training complete. Files saved!")