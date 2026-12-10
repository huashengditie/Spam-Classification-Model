# Spam Classification Model

A machine-learning classifier that separates spam from normal (ham) text messages using word choice and word-frequency patterns.

- **Pipeline:** dataset preprocessing, `CountVectorizer` bag-of-words features, Multinomial Naive Bayes training, and confusion-matrix evaluation.
- **Wider use:** the same language-pattern approach can be adapted to other text, such as clinical notes or patient journals. For example, it could track recovery by changes in word usage and emotional tone.

## What it does

- Trains a Multinomial Naive Bayes classifier on the SMS Spam Collection dataset.
- Classifies example messages as SPAM or HAM and prints the predictions.
- Saves four charts:
  - `spam_vs_normal_donut.png`: class balance
  - `normal_top_terms.png` and `spam_top_terms.png`: most frequent terms per class
  - `classification_confusion_matrix.png`: confusion matrix

## Requirements

Python 3 with:

```bash
pip install -r requirements.txt
```

## How to run

1. Download the SMS Spam Collection dataset and save it as `spam.csv` in this folder. It is not included in the repository.
2. Run:

   ```bash
   python main.py
   ```

## Notes

- The word-frequency charts use fixed example term counts for display; they are not computed from the dataset.
- The confusion matrix uses a pink colour gradient.
