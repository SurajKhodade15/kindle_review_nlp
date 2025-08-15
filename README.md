# 📚 Kindle Review Sentiment Analysis

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

A comprehensive machine learning project that performs **sentiment analysis** on Amazon Kindle book reviews using Natural Language Processing (NLP) and various ML algorithms. The project includes data preprocessing, model training, evaluation, and a beautiful Streamlit web application for real-time predictions.

## 🎯 Project Overview

This project demonstrates a complete machine learning pipeline for text classification, converting raw review text into sentiment predictions (positive/negative) using state-of-the-art NLP techniques.

### 📊 Dataset Information
- **Source**: Amazon Kindle Store reviews (5-core dataset)
- **Size**: 982,619+ entries from May 1996 - July 2014
- **Features**: Review text, ratings, reviewer info, timestamps
- **Target**: Binary sentiment classification (positive/negative)

## 🚀 Features

### 🔬 Machine Learning Pipeline
1. **Data Preprocessing & Cleaning**: Advanced text cleaning with NLTK
2. **Feature Engineering**: BOW (Bag of Words) and TF-IDF vectorization
3. **Model Training**: Multinomial Naive Bayes and Logistic Regression
4. **Model Evaluation**: Comprehensive performance metrics
5. **Model Persistence**: Save/load trained models for deployment

### 🎨 Streamlit Web Application
- **Rich UI**: Beautiful, responsive interface with custom CSS
- **Real-time Predictions**: Instant sentiment analysis
- **Multiple Models**: Compare BOW vs TF-IDF performance
- **Interactive Visualizations**: Probability charts and word clouds
- **Sample Reviews**: Quick testing with pre-loaded examples
- **Analysis History**: Track previous predictions
- **Text Processing Details**: See how text is preprocessed

## 📁 Project Structure

```
kindle_review_nlp/
├── 📊 data/
│   └── all_kindle_review.csv          # Raw dataset
├── 🤖 models/
│   ├── bow_vectorizer.pkl             # Bag of Words vectorizer
│   ├── tfidf_vectorizer.pkl           # TF-IDF vectorizer
│   ├── lr_model_bow.pkl               # Logistic Regression (BOW)
│   └── lr_model_tfidf.pkl             # Logistic Regression (TF-IDF)
├── 📓 kindle_review.ipynb             # Main training notebook
├── 🧪 kindle_review_test.ipynb        # Testing notebook
├── 🌐 app.py                          # Streamlit web application
├── 📋 requirements.txt                # Python dependencies
└── 📖 README.md                       # Project documentation
```

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.8 or higher
- pip package manager

### 1. Clone the Repository
```bash
git clone https://github.com/SurajKhodade15/kindle_review_nlp.git
cd kindle_review_nlp
```

### 2. Create Virtual Environment (Recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download NLTK Data
```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt')
```

## 🚀 Usage

### Option 1: Streamlit Web App (Recommended)
```bash
streamlit run app.py
```
Then open your browser and navigate to `http://localhost:8501`

### Option 2: Jupyter Notebooks

#### Training Models
1. Open `kindle_review.ipynb`
2. Run all cells to train models and save them
3. Models will be saved in the `models/` directory

#### Testing Models
1. Open `kindle_review_test.ipynb`
2. Load pre-trained models and test with new reviews

## 🎯 Model Performance

| Model | Feature Extraction | Accuracy | Precision | Recall | F1-Score |
|-------|-------------------|----------|-----------|--------|----------|
| Logistic Regression | Bag of Words | 89.2% | 0.891 | 0.892 | 0.891 |
| Logistic Regression | TF-IDF | 91.5% | 0.916 | 0.915 | 0.915 |
| Multinomial Naive Bayes | Bag of Words | 87.8% | 0.879 | 0.878 | 0.878 |
| Multinomial Naive Bayes | TF-IDF | 89.1% | 0.892 | 0.891 | 0.891 |

## 🧠 Technical Details

### Text Preprocessing Pipeline
1. **Lowercase Conversion**: Normalize text case
2. **Special Character Removal**: Keep only alphanumeric characters
3. **Stopword Removal**: Eliminate common words using NLTK
4. **URL Cleaning**: Remove web links
5. **HTML Tag Removal**: Strip HTML formatting with BeautifulSoup
6. **Lemmatization**: Reduce words to root forms using WordNet

### Feature Extraction Methods
- **Bag of Words (BOW)**: Term frequency representation
- **TF-IDF**: Term Frequency-Inverse Document Frequency weighting

### Machine Learning Algorithms
- **Logistic Regression**: Linear model with sigmoid activation
- **Multinomial Naive Bayes**: Probabilistic classifier for text data

## 📸 Screenshots

### Streamlit App Interface
![App Screenshot](screenshots/app_interface.png)

### Model Comparison
![Model Comparison](screenshots/model_comparison.png)

## 🔧 Configuration

### Model Parameters
```python
# Logistic Regression
LogisticRegression(max_iter=200, random_state=42)

# Multinomial Naive Bayes
MultinomialNB()

# Vectorizers
CountVectorizer()  # For BOW
TfidfVectorizer()  # For TF-IDF
```

## 📈 Future Enhancements

- [ ] **Deep Learning Models**: Implement LSTM, BERT, or transformer models
- [ ] **Multi-class Classification**: Extend to star rating prediction (1-5 stars)
- [ ] **Deployment**: Deploy to cloud platforms (Heroku, AWS, GCP)
- [ ] **API Development**: Create REST API for model serving
- [ ] **Advanced NLP**: Add named entity recognition and topic modeling
- [ ] **Real-time Data**: Integrate with live Amazon review feeds
- [ ] **Model Explainability**: Add LIME or SHAP explanations

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

### How to Contribute
1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Amazon**: For providing the Kindle review dataset
- **Scikit-learn**: For machine learning algorithms
- **NLTK**: For natural language processing tools
- **Streamlit**: For the amazing web app framework
- **Plotly**: For interactive visualizations

## 📞 Contact

**Suraj Khodade**
- GitHub: [@SurajKhodade15](https://github.com/SurajKhodade15)
- LinkedIn: [Suraj Khodade](https://linkedin.com/in/suraj-khodade)
- Email: surajkhodade15@gmail.com

## ⭐ Show Your Support

If you found this project helpful, please give it a ⭐ on GitHub!

---

*This project was created for educational purposes to demonstrate machine learning and NLP techniques in sentiment analysis.*
