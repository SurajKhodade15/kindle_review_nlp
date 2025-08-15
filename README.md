# Kindle Review Sentiment Analysis

This project performs sentiment analysis on Amazon Kindle book reviews using machine learning and natural language processing (NLP).

## Workflow
1. **Data Preprocessing**: Cleans and prepares review text (lowercasing, removing special characters, stopwords, URLs, HTML tags, lemmatization).
2. **Feature Extraction**: Converts text to numerical features using Bag-of-Words (BOW) and TFIDF vectorization.
3. **Model Training**: Trains Naive Bayes and Logistic Regression models to classify reviews as positive or negative.
4. **Evaluation**: Prints accuracy and classification reports for each model.
5. **Model Saving**: Saves trained models and vectorizers as `.pkl` files for reuse.
6. **Testing Notebook**: Use the provided `kindle_review_test.ipynb` to test new reviews using saved models.

## Files
- `kindle_review.ipynb`: Main notebook for training and evaluation.
- `kindle_review_test.ipynb`: Notebook for loading models and testing on new data.
- `all_kindle_review.csv`: Dataset of Kindle reviews.
- `bow_vectorizer.pkl`, `tfidf_vectorizer.pkl`: Saved vectorizers.
- `lr_model_bow.pkl`, `lr_model_tfidf.pkl`: Saved Logistic Regression models.

## How to Run
1. Open `kindle_review.ipynb` and run all cells to train models and save pickle files.
2. Open `kindle_review_test.ipynb` to test sentiment prediction on new review text.

## Requirements
- Python 3.8+
- pandas, numpy, scikit-learn, nltk, matplotlib, pickle

## Theory
- **Sentiment Analysis**: Classifies text as positive or negative using supervised learning.
- **Bag-of-Words/TFIDF**: Converts text to numeric features for ML models.
- **Logistic Regression**: Linear model for binary classification.

## Author
- Project for learning NLP and ML basics with real-world data.
