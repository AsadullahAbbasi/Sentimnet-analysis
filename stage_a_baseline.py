



"""### Step 1: Import necessary libraries

First, we'll import all the required libraries for data manipulation, text processing, model training, and evaluation.
"""

import pandas as pd
import string
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

"""### Step 2: Load and inspect the data

The code reads the `data.csv` file, specifically handling commas within the 'message' field by reconstructing the message before splitting the sentiment and intent. It then creates a Pandas DataFrame and displays initial statistics about the dataset, such as the total number of messages and the distribution of sentiment and intent labels.
"""

# Step 1: Load data (handle commas in messages)
with open('data_with_intent.csv', 'r', encoding='utf-8') as f:
    lines = f.readlines()

data = []
for line in lines[1:]:
    parts = line.strip().split(',')
    # Reconstruct message if it contained commas
    message_parts = parts[:-2]
    sentiment = parts[-2]
    intent = parts[-1]
    message = ','.join(message_parts) # Join parts back into a single message string
    data.append([message, sentiment, intent])

df = pd.DataFrame(data, columns=['message', 'sentiment', 'intent'])

print("Number of messages:", len(df))
print("Sentiment distribution:\n", df['sentiment'].value_counts())
print("Intent distribution:\n", df['intent'].value_counts())

"""### Step 3: Preprocess text data

A `preprocess` function is defined to convert text to lowercase and remove punctuation. This function is then applied to the 'message' column to create a new 'processed' column in the DataFrame.
"""

# Step 2: Preprocess
def preprocess(text):
    import re
    # Convert to lowercase
    text = text.lower()
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    # Remove mentions and hashtags (but keep the text after)
    text = re.sub(r'@\w+', '', text)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    # Keep punctuation for sentiment (exclamation marks, question marks matter)
    # Just remove some special characters but keep ! ? and -
    text = re.sub(r'[^\w\s!?\-.]', '', text)
    return text

df['processed'] = df['message'].apply(preprocess)

"""### Step 4: Split data into training and testing sets

The preprocessed text data (`X`) and the target variables (sentiment `y_sent` and intent `y_int`) are split into training and testing sets. A test size of 20% is used, ensuring that the model is evaluated on unseen data.
"""

# Steps 3: Split
X = df['processed']
y_sent = df['sentiment']
y_int = df['intent']

X_train, X_test, y_train_sent, y_test_sent, y_train_int, y_test_int = train_test_split(
    X, y_sent, y_int, test_size=0.2, random_state=42
)

"""### Step 5: Vectorize text data using TF-IDF

`TfidfVectorizer` is used to convert the textual data into numerical feature vectors. This process involves fitting the vectorizer on the training data and then transforming both the training and testing sets.
"""

# Step 4: Vectorize
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2, max_df=0.9)
X_train_tf = vectorizer.fit_transform(X_train)
X_test_tf = vectorizer.transform(X_test)

"""### Step 6: Train and evaluate Sentiment Model

A Logistic Regression model is trained to classify sentiment. The `multi_class='ovr'` (One-vs-Rest) strategy is used for multi-class classification. After training, the model's performance is evaluated using a classification report, which includes precision, recall, and F1-score.
"""

# Step 5: Train and Evaluate Sentiment model
clf_sent = LogisticRegression(solver='lbfgs', max_iter=500, class_weight='balanced')
clf_sent.fit(X_train_tf, y_train_sent)
pred_sent = clf_sent.predict(X_test_tf)
print("\nSentiment Report:\n", classification_report(y_test_sent, pred_sent))

# Step 6: Train and Evaluate Intent model
# Use class_weight='balanced' to handle imbalanced classes
clf_int = LogisticRegression(solver='lbfgs', max_iter=500, class_weight='balanced')
clf_int.fit(X_train_tf, y_train_int)
pred_int = clf_int.predict(X_test_tf)
print("\nIntent Report:\n", classification_report(y_test_int, pred_int))

"""### Step 9: Test the models with new input"""

new_messages = [
    "I am very happy with your service!",
    "My internet connection is constantly dropping, this is unacceptable.",
    "Can you tell me more about your premium package?",
    "The app is working perfectly fine."
]

# Preprocess new messages
processed_new_messages = [preprocess(msg) for msg in new_messages]

# Vectorize new messages
X_new_tf = vectorizer.transform(processed_new_messages)

# Predict sentiment and intent
predicted_sentiment = clf_sent.predict(X_new_tf)
predicted_intent = clf_int.predict(X_new_tf)

print("\n--- New Message Predictions ---")
for i, message in enumerate(new_messages):
    print(f"Message: {message}")
    print(f"  Predicted Sentiment: {predicted_sentiment[i]}")
    print(f"  Predicted Intent: {predicted_intent[i]}\n")

"""### Step 8: Calculate sentiment uncertainty

Finally, the code calculates the prediction probabilities for the sentiment model. It identifies predictions where the maximum probability (confidence) is below a certain threshold (0.7 in this case), indicating uncertainty in the model's prediction, and prints the number of such uncertain predictions.
"""

# Step 7: Uncertainty
proba_sent = clf_sent.predict_proba(X_test_tf)
max_proba_sent = np.max(proba_sent, axis=1)
uncertain_sent = max_proba_sent < 0.7
print("Number of uncertain sentiment predictions (max probability < 0.7):", np.sum(uncertain_sent))