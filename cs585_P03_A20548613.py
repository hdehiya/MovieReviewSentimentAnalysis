import sys
import pandas as pd
import numpy as np
import re
from scipy.sparse import lil_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from collections import Counter
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

# command-line argument default values
DEFAULT_TRAIN_SIZE = 80
DEFAULT_ALGO = 0  # 0 for naive bayes, 1 for logistic regression

# naive Bayes implementation
class NaiveBayesClassifier:
    def __init__(self):
        self.classes = None
        self.class_priors = {}
        self.word_likelihoods = {}

    def train(self, X, y):
        self.classes = np.unique(y)
        
        # create vocabulary
        vocab = set(word for sentence in X for word in sentence.split())
        self.vocab_size = len(vocab)
        self.vocab = vocab

        # initialize dictionaries
        class_word_counts = {cls: {word: 1 for word in vocab} for cls in self.classes}
        class_total_counts = {cls: len(vocab) for cls in self.classes}
        class_doc_counts = {cls: 0 for cls in self.classes}

        for sentence, label in zip(X, y):
            class_doc_counts[label] += 1
            for word in sentence.split():
                class_word_counts[label][word] += 1
                class_total_counts[label] += 1

        # calculate priors and likelihoods
        total_docs = len(X)
        self.class_priors = {cls: class_doc_counts[cls] / total_docs for cls in self.classes}
        self.word_likelihoods = {
            cls: {word: count / class_total_counts[cls] for word, count in class_word_counts[cls].items()}
            for cls in self.classes
        }

    def predict(self, sentence):
        scores = {}
        for cls in self.classes:
            log_prior = np.log(self.class_priors[cls])
            log_likelihood = sum(
                np.log(self.word_likelihoods[cls].get(word, 1 / self.vocab_size)) for word in sentence.split()
            )
            scores[cls] = log_prior + log_likelihood
        predicted_class = max(scores, key=scores.get)
        label_mapping = {0: 'negative', 1: 'positive'}
        predicted_label = label_mapping[predicted_class]
        probabilities = {cls: np.exp(score - max(scores.values())) for cls, score in scores.items()}
        total_prob = sum(probabilities.values())
        normalized_probs = {cls: prob / total_prob for cls, prob in probabilities.items()}
        normalized_probs_readable = {label_mapping[cls]: prob for cls, prob in normalized_probs.items()}
        return predicted_class, normalized_probs_readable
    
def load_data(file_path):
    data = pd.read_csv("IMDB Dataset.csv")
    # data cleaning and preprocessing
    data = data.drop_duplicates()
    data['review'] = data['review'].apply(remove_html_tags)  # remove HTML tags
    data['review'] = data['review'].str.lower()
    data['sentiment'] = data['sentiment'].map({'negative': 0, 'positive': 1})
    return data

def remove_html_tags(text):
    html_tag_pattern = re.compile(r'<.*?>')  # matches any content within <>
    return re.sub(html_tag_pattern, '', text)

def evaluate(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    metrics = {
        'True Positives': tp,
        'True Negatives': tn,
        'False Positives': fp,
        'False Negatives': fn,
        'Sensitivity (Recall)': recall_score(y_true, y_pred, pos_label=1),
        'Specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
        'Precision': precision_score(y_true, y_pred, pos_label=1),
        'Negative Predictive Value': tn / (tn + fn) if (tn + fn) > 0 else 0,
        'Accuracy': accuracy_score(y_true, y_pred),
        'F1-Score': f1_score(y_true, y_pred),
    }
    return metrics

class vectorize:
    def __init__(self):
        self.vocabulary = {}

    def fit(self, texts):
        # get vocab
        unique_words = set()
        for text in texts:
            words = text.split()
            unique_words.update(words)
        self.vocabulary = {word: idx for idx, word in enumerate(sorted(unique_words))}

    def transform(self, texts):
        vectors = lil_matrix((len(texts), len(self.vocabulary)))  # sparse matrix init
        for i, text in enumerate(texts):
            for word in text.split():
                if word in self.vocabulary:
                    vectors[i, self.vocabulary[word]] += 1
        return vectors.tocsr()

    def fit_transform(self, texts):
        self.fit(texts)
        return self.transform(texts)


def main():
    if len(sys.argv) != 3:
        algo = DEFAULT_ALGO
        train_size = DEFAULT_TRAIN_SIZE
    else:
        algo = int(sys.argv[1])
        train_size = int(sys.argv[2])
        if not (50 <= train_size <= 80):
            train_size = DEFAULT_TRAIN_SIZE
            
    print(f"Dehiya, Harneet Kaur, A20548613 solution:")

    print(f"Training set size: {train_size} %")
    print(f"Classifier type: {'Naive Bayes' if algo == 0 else 'Logistic Regression'}")
    
    print(f"Training classifier...")

    # load dataset
    data = load_data("IMDB Dataset.csv")
    X = data['review']
    y = data['sentiment']

    # split dataset
    train_cutoff = int(len(X) * train_size / 100)
    print(f"For debugging: Train cutoff index - {train_cutoff}")
    
    test_start = int(len(X) * 80 / 100) # always last 20%
    print(f"For debugging: Test start index - {test_start}")
    X_train, X_test = X[:train_cutoff], X[test_start:]
    
    print(f"For debugging: Train size - {len(X_train)}")
    print(f"For debugging: Test size - {len(X_test)}")
    
    y_train, y_test = y[:train_cutoff], y[test_start:]

    if algo == 0:
        # NB
        classifier = NaiveBayesClassifier()
        classifier.train(X_train, y_train)
        y_pred = [classifier.predict(sentence)[0] for sentence in X_test]
    else:
        # LR
        vectorizer = vectorize()
        X_train_vect = vectorizer.fit_transform(X_train)
        X_test_vect = vectorizer.transform(X_test)

        classifier = LogisticRegression(max_iter = 10000)
        classifier.fit(X_train_vect, y_train)
        y_pred = classifier.predict(X_test_vect)

    print(f"Testing classifier...")
    metrics = evaluate(y_test, y_pred)
    print(f"Test results / metrics:")
    for metric, value in metrics.items():
        print(f"{metric}: {value}")

    while True:
        user_input = input("Enter your sentence/document: ")
        if algo == 0:
            label, probs = classifier.predict(user_input)
            print(f"Predicted Label: {'positive' if label == 1 else 'negative'}")
            """
            if label == 0:
                print(f"was classified as negative.")
            else:
                print(f"was classified as positive.")
                """
            for cls, prob in probs.items():
                print(f"P({cls} | S) = {prob}")
        else:
            user_vect = vectorizer.transform([user_input])
            label = classifier.predict(user_vect)[0]
            # Get predictions and probabilities
            #sentence_probability = classifier.predict_proba(user_vect)  # Probabilities for each class
            print(f"Predicted Label: {'positive' if label == 1 else 'negative'}")
            """
            if label == 0:
                print(f"was classified as negative.")
            else:
                print(f"was classified as positive.")
                """
            #print(f"{sentence_probability}")
            #print(f"P(negative | S): {sentence_probability[0, 0]:.4f}")
            #print(f"P(positive | S): {sentence_probability[0, 1]:.4f}")
        cont = input("Do you want to enter another sentence [Y/N]? ").strip().lower()
        if cont != 'y':
            break
        else:
            continue

if __name__ == "__main__":
    main()
