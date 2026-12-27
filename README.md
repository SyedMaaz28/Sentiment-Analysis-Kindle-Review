# Sentiment Analysis on Kindle Review Dataset

A Python notebook demonstrating binary sentiment classification on Kindle reviews.

## What the notebook does

- Loads the local `all_kindle_review.csv` file and uses the `reviewText` and `rating` columns.
- Maps ratings below 3 to class 0 and ratings of 3 or above to class 1.
- Normalizes review text, removes stop words and applies lemmatization.
- Uses an 80/20 train/test split with a fixed random seed (42).
- Compares bag-of-words and TF-IDF representations with multinomial Naive Bayes classifiers.

## Run the notebook

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install notebook
python -m nltk.downloader stopwords wordnet
python -m notebook main.ipynb
```

Run the cells in order. The last cells calculate the accuracy of both models on the held-out test set. The labels are derived from star ratings, so the neutral three-star reviews are included in class 1; the labels are not independently annotated sentiment judgments.
