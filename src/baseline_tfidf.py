from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from src.data import load_clinc150, split_xy

data = load_clinc150("data/raw/data_oos_plus.json")

X_train , y_train = split_xy(data["train"])
X_val, y_val = split_xy(data["val"])

# 1. turn sentences into TF-IDF numbers
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_val_vec = vectorizer.transform(X_val)


# 2. train the classifier
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)
predictions = model.predict(X_val_vec)
print("predictions: ", predictions)
print("val accuracy:", accuracy_score(y_val, predictions))
probs = model.predict_proba(X_val_vec)    # one row per sentence, 150 probabilities each
print(probs.shape)
confidence = probs.max(axis = 1)

for i in range(5):
    print(X_val[i], "Predicted:", predictions[i], "| conf: ", round(confidence[i], 2), "| true", y_val[i])
