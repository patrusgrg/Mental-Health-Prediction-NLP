# Mental Health Text Classification and Topic Modeling

## Project Overview

This project analyzes mental health–related social media text using Natural Language Processing (NLP) and machine learning techniques. It combines **text classification** to predict mental health statuses (Anxiety, Depression, Bipolar, Normal, Stress, Suicidal, Personality Disorder) with **topic modeling** to uncover major themes in mental-health–related statements.

**Dataset:** [Sentiment Analysis for Mental Health](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health) (Kaggle)

---

## Project Goals

1. **Preprocess raw mental-health text** using normalization, stopword removal, and lemmatization
2. **Build and compare multiple NLP classification models:**
   - Logistic Regression
   - Linear SVM (Support Vector Machine)
   - Multinomial Naive Bayes
3. **Tune model hyperparameters** using cross-validation and grid search
4. **Select the best predictive model** based on accuracy and macro-F1 performance
5. **Perform topic modeling (LDA)** to uncover major themes in mental-health statements
6. **Analyze topic distributions** across different mental health categories
7. **Discuss real-world applications** of automated NLP for mental-health monitoring

---

## Key Results

### Model Performance

| Model | Accuracy | Macro F1 Score |
|-------|----------|----------------|
| **Logistic Regression** | **76.17%** | **0.7338** |
| Linear SVM | 75.59% | 0.7259 |
| Multinomial Naive Bayes | 71.72% | 0.6703 |

**Winner:** Logistic Regression achieved the highest performance and was selected as the best model due to its consistent robustness across all mental health classes.

### LDA Topics Discovered

**7 distinct topics** were identified:

1. **Medical/Bipolar** - Keywords: bipolar, depression, medication, psychiatrist
2. **Life Reflections** - Keywords: life, year, know, time, thought, feel, people
3. **Work/Daily Life Stress** - Keywords: work, job, day, school, week
4. **Personal Wants/Goals** - Keywords: want, year, friend, life, aspiration
5. **Anxiety/Internal State** - Keywords: anxiety, feel, dont, like, really
6. **Emotional Distress/Hopelessness** - Keywords: feel, like, anymore, make, hopeless
7. **Everyday Concerns** - Keywords: dont, want, money, good, need

**Topic Distribution Insight:** Different mental health statuses show distinct topic signatures:
- **Anxiety** → dominated by Topic #5 (Anxiety/Internal State)
- **Bipolar** → heavily involves Topic #1 (Medical/Bipolar)
- **Depression** → features Topics #2 and #6 (Life Reflections & Emotional Distress)
- **Suicidal** → strongly associated with Topic #6 (Emotional Distress/Hopelessness)
- **Stress** → linked to Topics #3 and #5 (Work/Daily Life Stress & Anxiety)

---

## Project Workflow

### 1. Data Loading & Exploration
- Download dataset from Kaggle using `kagglehub`
- Load 'Combined Data.csv' and explore class distribution
- Check for missing values and data types

### 2. Feature Engineering (Text Preprocessing)
The preprocessing pipeline includes:
- **Lowercasing:** Convert all text to lowercase
- **URL Removal:** Strip out HTTP/HTTPS links
- **Punctuation & Number Removal:** Keep only letters and spaces
- **Character Normalization:** Reduce repeated characters
- **Tokenization:** Split text into words
- **Stopword Removal:** Filter out common English words
- **Lemmatization:** Convert words to base forms

```python
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'(.)\1+', r'\1\1', text)
    tokens = text.split()
    cleaned_tokens = [lemmatizer.lemmatize(word) for word in tokens 
                     if word not in stop_words]
    return " ".join(cleaned_tokens)
```

### 3. Data Splitting
- **Train Set:** 80% (stratified by status)
- **Test Set:** 20%
- Stratification ensures balanced class distribution in both sets

### 4. Model Training with Grid Search

All models use a **Pipeline** combining TF-IDF vectorization with classification, preventing data leakage:

#### Logistic Regression
```python
param_grid_lr = {
    'tfidf__ngram_range': [(1, 1), (1, 2)],
    'tfidf__max_features': [10000, 25000],
    'clf__C': [0.1, 1.0, 10.0],
    'clf__penalty': ['l1', 'l2'],
    'clf__class_weight': ['balanced']
}
```

#### Linear SVM
```python
param_grid_svc = {
    'tfidf__ngram_range': [(1, 1), (1, 2)],
    'tfidf__max_features': [10000, 25000],
    'clf__C': [0.1, 1.0, 10.0],
    'clf__class_weight': ['balanced']
}
```

#### Multinomial Naive Bayes
```python
param_grid_mnb = {
    'tfidf__ngram_range': [(1, 1), (1, 2)],
    'tfidf__max_features': [10000, 25000],
    'clf__alpha': [0.1, 0.5, 1.0, 2.0]
}
```

**Cross-Validation:** 3-5 fold CV with **F1-Macro** as the scoring metric (best for imbalanced multi-class data)

### 5. Model Evaluation
- **Accuracy** and **Macro F1 Score** on test set
- **Classification Reports** (precision, recall, F1 per class)
- **Confusion Matrices** visualized as heatmaps

### 6. Topic Modeling (LDA)

- **Vectorization:** CountVectorizer (bag-of-words) for LDA compatibility
  - max_df=0.95, min_df=5, stop_words='english'
- **LDA Configuration:** 7 topics, batch learning
- **Topic Interpretation:** Top 15 keywords per topic with weights

---

## Technologies & Libraries

### Core Dependencies
```
numpy              - Numerical computing
pandas             - Data manipulation
matplotlib         - Visualization
seaborn            - Statistical graphics
scikit-learn       - ML models and preprocessing
nltk               - NLP preprocessing
kagglehub          - Kaggle dataset download
```

### Key Modules Used
- **Text Preprocessing:** NLTK (stopwords, lemmatization)
- **Vectorization:** TfidfVectorizer, CountVectorizer
- **Classification:** LogisticRegression, LinearSVC, MultinomialNB
- **Model Selection:** GridSearchCV, train_test_split
- **Topic Modeling:** LatentDirichletAllocation (LDA)
- **Evaluation:** Classification_report, confusion_matrix, f1_score

---

## Installation & Setup

### Prerequisites
- Python 3.8+
- Jupyter Notebook

### Clone Repository
```bash
git clone https://github.com/patrusgrg/Mental-Health-Prediction-NLP.git
cd Mental-Health-Prediction-NLP
```

### Install Dependencies
```bash
pip install numpy pandas matplotlib seaborn scikit-learn nltk kagglehub
```

### Download NLTK Data
The notebook automatically downloads required NLTK resources:
```python
nltk.download('stopwords')
nltk.download('wordnet')
```

### Run Notebook
```bash
jupyter notebook CaseStudy3.ipynb
```

---

## File Structure

```
Mental-Health-Prediction-NLP/
├── CaseStudy3.ipynb          # Main Jupyter notebook with all code
├── README.md                 # This file
├── Combined Data.csv         # Dataset (auto-downloaded)
└── .git/                     # Version control
```

---

## How to Use

1. **Open the notebook:** `CaseStudy3.ipynb`
2. **Run cells sequentially:** Each section builds upon the previous one
3. **Key sections:**
   - **Cell 1-2:** Load libraries and data
   - **Cell 3:** Data preprocessing with `preprocess_text()`
   - **Cell 4-6:** Train/test split
   - **Cell 7-10:** Grid search for each model
   - **Cell 11:** Model evaluation and comparison
   - **Cell 12-14:** LDA topic modeling
   - **Cell 15-18:** Visualizations and analysis

---

## Model Performance Insights

### Why Logistic Regression Won?
- **Robust to imbalanced data** with class weighting
- **Efficient training** even with large feature sets
- **Interpretable** coefficients for feature importance
- **Stable performance** across all mental health classes

### Why SVM Came Second?
- Strong performance on most classes
- Good generalization with regularization tuning
- Slightly worse on minority classes (Suicidal, Personality Disorder)

### Why Naive Bayes Underperformed?
- **Assumes word independence** (violates NLP reality)
- Struggles with long, complex mental-health narratives
- Less effective with TF-IDF features

---

## Topic Analysis Highlights

### Class-Specific Findings

**Anxiety Documents:**
- Dominated by internal emotional expressions
- Topic #5 (Anxiety/Internal State) appears in ~40-50% of documents
- Shows explicit use of anxiety-related vocabulary

**Depression Documents:**
- Mixed themes of hopelessness and life reflection
- Topics #2 and #6 are equally prominent
- Reflects existential questioning common in depression

**Suicidal Documents (Critical):**
- Strong presence of Topic #6 (Emotional Distress/Hopelessness)
- Keywords: "anymore", "dont", "can't", suggesting despair
- This topic can serve as a risk indicator

**Normal Documents:**
- Most diverse topic distribution
- No single dominant topic
- Broader, less focused discussions

---

## Real-World Applications

### 1. **Mental Health Monitoring Systems**
Deploy the trained Logistic Regression model as an API to screen social media posts for signs of mental health crises.

### 2. **Risk Stratification**
Use Topic #6 (Emotional Distress/Hopelessness) as a risk indicator; documents heavily weighted on this topic may warrant intervention.

### 3. **Sentiment-Aware Chatbots**
Route conversations containing Topic #5 (Anxiety) or Topic #6 (Hopelessness) to specialized mental health chatbot responses.

### 4. **Research & Epidemiology**
Analyze topic trends over time or across demographics to identify emerging mental health concerns in population data.

### 5. **Content Moderation**
Automatically flag posts with high Topic #6 scores for human review by mental health professionals.

---

## Future Improvements

1. **Advanced Models:** 
   - Fine-tune transformer models (BERT, RoBERTa)
   - Use ensemble methods combining all three models
   
2. **Better Topic Modeling:**
   - Experiment with n_components (5, 10, 15)
   - Use TopMine or other topic coherence optimization
   
3. **Class Imbalance Handling:**
   - Implement SMOTE (Synthetic Minority Over-sampling)
   - Use weighted loss functions in neural networks
   
4. **Interpretability:**
   - SHAP values for model predictions
   - Attention visualization for deep learning models
   
5. **Deployment:**
   - Build REST API with Flask/FastAPI
   - Create web UI for predictions
   - Real-time monitoring dashboard

---

## Results Summary

**Classification:** Logistic Regression achieves 76.17% accuracy  
**Topic Modeling:** 7 interpretable topics successfully extracted  
**Actionable Insights:** Clear topic-to-status associations identified  
**Real-World Ready:** Model can be deployed for mental health monitoring  

---

## References

- **Dataset:** [Sentiment Analysis for Mental Health - Kaggle](https://www.kaggle.com/datasets/suchintikasarkar/sentiment-analysis-for-mental-health)
- **Scikit-Learn Documentation:** https://scikit-learn.org/
- **NLP Best Practices:** Bird, Klein & Loper (2009), Natural Language Processing with Python
- **LDA Topic Modeling:** Blei, Ng & Jordan (2003), "Latent Dirichlet Allocation"

---

## Author

**Patrus Gurung**  
GitHub: [@patrusgrg](https://github.com/patrusgrg)

---

## License

This project is open-source and available under the MIT License.

---

## Questions or Feedback?

Feel free to open an issue or contact the author for improvements, bug reports, or collaboration opportunities.
