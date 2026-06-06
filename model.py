from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
train_data = [
    "python machine learning data science",
    "java spring backend developer",
    "recruitment hr management",
    "accounting finance banking",
]
labels = [
    "Data Science",
    "IT",
    "HR",
    "Finance"
]
vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(train_data)
model = MultinomialNB()
model.fit(X_train, labels)
def predict_category(text):
    vec = vectorizer.transform([text])
    return model.predict(vec)[0]
