# 🐦 Natural Language Processing with Disaster Tweets

A Natural Language Processing (NLP) project for the Kaggle "Natural Language Processing with Disaster Tweets" competition. Using TF-IDF vectorization and Logistic Regression, this project classifies tweets as real disaster-related or not, achieving a **Kaggle score of 0.80140** and ranking **#274** on the public leaderboard.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-FF6F00?style=for-the-badge&logo=natural-language-processing&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)
![Score](https://img.shields.io/badge/Score-0.80140-success?style=for-the-badge)
![Rank](https://img.shields.io/badge/Rank-274-blue?style=for-the-badge)

---

## 📑 Table of Contents

- [Competition Overview](#competition-overview)
- [Project Achievement](#project-achievement)
- [Dataset Information](#dataset-information)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
- [Text Preprocessing](#text-preprocessing)
- [Feature Extraction](#feature-extraction)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Model Architecture](#model-architecture)
- [Model Performance](#model-performance)
- [Visualizations](#visualizations)
- [Kaggle Submission](#kaggle-submission)
- [Key Insights](#key-insights)
- [Technologies Used](#technologies-used)
- [Project Structure](#project-structure)
- [Future Improvements](#future-improvements)
- [Lessons Learned](#lessons-learned)
- [Contributing](#contributing)
- [Author](#author)

---

## 🎯 Competition Overview

### Kaggle Competition Details

**Competition:** [Natural Language Processing with Disaster Tweets](https://www.kaggle.com/c/nlp-getting-started)

**Objective:** Predict which tweets are about real disasters and which are not

**Challenge Type:** Binary Text Classification (Real Disaster: 1, Not Disaster: 0)

**Evaluation Metric:** F1 Score (harmonic mean of precision and recall)

**Competition Status:** Getting Started NLP Competition

### Real-World Application

Twitter has become an important communication channel in times of emergency. Ubiquity of smartphones enables people to announce an emergency they're observing in real-time. Because of this, humanitarian organizations and news agencies are increasingly interested in programmatically monitoring Twitter.

**Use Cases:**
- 🚨 Emergency response automation
- 📰 News verification systems
- 🏥 Crisis management platforms
- 🌍 Disaster monitoring systems
- 📊 Social media analytics

---

## 🏆 Project Achievement

### Competition Results

**🎖️ Kaggle Public Score: 0.80140 (F1 Score)**

**📊 Leaderboard Rank: #274**

**🎉 Achievement Badge: "Your First Entry! Welcome to the leaderboard!"**

**Performance Breakdown:**
- Successfully achieved **80.14% F1 Score** on test set
- Balanced precision and recall
- Simple yet effective NLP pipeline
- Logistic Regression with TF-IDF features

**Predicted Distribution:**
- Training disaster rate: 42.97% (3,271/7,613)
- Predicted disaster rate: 33.77% (1,102/3,263)
- Model shows conservative prediction tendency

---

## 📊 Dataset Information

### Source
**Kaggle Competition Dataset** - Twitter Disaster Classification

### Dataset Statistics

| Dataset | Records | Features | Disaster Rate |
|---------|---------|----------|---------------|
| **Train** | 7,613 tweets | 5 columns | 42.97% (3,271 disasters) |
| **Test** | 3,263 tweets | 4 columns | Unknown (to predict) |
| **Total** | 10,876 tweets | 4 features + 1 target | ~40% estimated |

### Features Description

#### Tweet Information
| Feature | Description | Type | Example |
|---------|-------------|------|---------|
| **id** | Unique tweet identifier | Integer | 1, 2, 3... |
| **text** | Tweet content | String | "Forest fire near La Ronge Sask. Canada" |
| **keyword** | Keyword from tweet (may be blank) | String | "fire", "earthquake", "flood" |
| **location** | User's location (may be blank) | String | "New York, NY", "London, UK" |

#### Target Variable
| Feature | Description | Values |
|---------|-------------|--------|
| **target** | Whether tweet is about real disaster | 0 = Not Disaster, 1 = Disaster |

### Sample Tweets

**Disaster Tweets (target=1):**
- "Our Deeds are the Reason of this #earthquake May ALLAH Forgive us all"
- "Forest fire near La Ronge Sask. Canada"
- "All residents asked to 'shelter in place' are being notified by officers"

**Non-Disaster Tweets (target=0):**
- "I love fruits" (metaphorical use of disaster words)
- "The fire in my heart burns bright" (figurative language)
- "Just watched Armageddon, great movie!" (entertainment reference)

### Missing Values

```python
# Missing value analysis
train.isnull().sum()
# keyword:    61 (0.8%)
# location: 2,533 (33.3%)
# text:         0 (0.0%)
# target:       0 (0.0%)
```

**Key Observation:** Location has significant missing data (33%), keyword is mostly present

---

## ✨ Features

### Text Processing
- ✅ **Text Cleaning**: URL removal, HTML tag removal, punctuation removal
- ✅ **Lowercasing**: Standardize text to lowercase
- ✅ **Special Character Removal**: Clean punctuation and symbols
- ✅ **Regex Processing**: Pattern-based text cleaning
- ✅ **Stop Word Handling**: Optional stop word removal

### Feature Engineering
- ✅ **TF-IDF Vectorization**: Term Frequency-Inverse Document Frequency
- ✅ **N-gram Features**: Unigrams and bigrams (1,2)
- ✅ **Max Features**: 10,000 vocabulary size
- ✅ **Tweet Length**: Character count feature
- ✅ **Keyword Analysis**: Disaster-related keywords

### Machine Learning
- ✅ **Logistic Regression**: Binary classification model
- ✅ **Max Iterations**: 1,000 (convergence guarantee)
- ✅ **Train-Test Split**: 80-20 validation
- ✅ **F1 Score Evaluation**: Competition metric
- ✅ **Full Data Training**: Final model on complete dataset

### Visualizations
- ✅ **Target Distribution**: Class balance analysis
- ✅ **Tweet Length Distribution**: Length patterns by class
- ✅ **Word Cloud**: Visual word frequency
- ✅ **Top Keywords**: Most common disaster keywords
- ✅ **Top Locations**: Geographic distribution
- ✅ **Common Words**: Frequency analysis
- ✅ **Correlation Heatmap**: Feature relationships

---

## 🚀 Installation

### Prerequisites
- Python 3.7 or higher
- Jupyter Notebook
- Kaggle account

### Step 1: Clone the Repository

```bash
git clone https://github.com/CODERGURU26/Disaster-Tweets-NLP.git
cd Disaster-Tweets-NLP
```

### Step 2: Install Dependencies

```bash
# Install required libraries
pip install pandas numpy matplotlib seaborn scikit-learn jupyter wordcloud

# Or use requirements.txt
pip install -r requirements.txt
```

**Required Libraries:**
```txt
pandas>=1.3.0
numpy>=1.21.0
matplotlib>=3.4.0
seaborn>=0.11.0
scikit-learn>=1.0.0
wordcloud>=1.8.0
jupyter>=1.0.0
```

### Step 3: Download Dataset

**Option 1: Manual Download**
1. Visit [Competition Data Page](https://www.kaggle.com/c/nlp-getting-started/data)
2. Download `train.csv`, `test.csv`, `sample_submission.csv`
3. Place in project directory

**Option 2: Kaggle API**
```bash
pip install kaggle
kaggle competitions download -c nlp-getting-started
unzip nlp-getting-started.zip
```

---

## 💻 Usage

### Quick Start

1. **Launch Jupyter Notebook**
   ```bash
   jupyter notebook
   ```

2. **Open Project Notebook**
   ```
   Natural_Language_Processing_with_Disaster_Tweets.ipynb
   ```

3. **Run All Cells**
   - Execute sequentially
   - Train model
   - Generate predictions

### Complete Pipeline

```python
import pandas as pd
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

# 1. Load data
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

# 2. Clean text
def clean_text(text):
    text = text.lower()
    text = re.sub(r"https\S+", "", text)  # Remove URLs
    text = re.sub(r"<.*?>", "", text)     # Remove HTML
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text

train['clean_text'] = train['text'].apply(clean_text)
test['clean_text'] = test['text'].apply(clean_text)

# 3. Vectorize
vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1,2))
X = vectorizer.fit_transform(train['clean_text'])
X_test = vectorizer.transform(test['clean_text'])
y = train['target']

# 4. Train model
model = LogisticRegression(max_iter=1000)
model.fit(X, y)

# 5. Predict
predictions = model.predict(X_test)

# 6. Create submission
submission = pd.DataFrame({
    'id': test['id'],
    'target': predictions
})
submission.to_csv('submission.csv', index=False)
```

---

## 🔍 Text Preprocessing

### 1. Text Cleaning Function

```python
import re
import string

def clean_text(text):
    """
    Clean tweet text for NLP processing
    
    Steps:
    1. Convert to lowercase
    2. Remove URLs
    3. Remove HTML tags
    4. Remove punctuation
    5. Remove extra whitespace
    """
    # Lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r"https\S+", "", text)
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"www\S+", "", text)
    
    # Remove HTML tags
    text = re.sub(r"<.*?>", "", text)
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    return text
```

### 2. Apply Cleaning

```python
# Apply to training data
train['clean_text'] = train['text'].apply(clean_text)

# Apply to test data
test['clean_text'] = test['text'].apply(clean_text)

# Example comparison
print("Original:", train['text'].iloc[0])
print("Cleaned:", train['clean_text'].iloc[0])
```

**Before Cleaning:**
```
"Our Deeds are the Reason of this #earthquake May ALLAH Forgive us all"
```

**After Cleaning:**
```
"our deeds are the reason of this earthquake may allah forgive us all"
```

### 3. Additional Cleaning (Optional)

```python
# Remove numbers
text = re.sub(r'\d+', '', text)

# Remove mentions (@username)
text = re.sub(r'@\w+', '', text)

# Remove hashtags
text = re.sub(r'#\w+', '', text)

# Remove emojis
text = re.sub(r'[^\w\s]', '', text)
```

---

## 🛠️ Feature Extraction

### TF-IDF Vectorization

**What is TF-IDF?**
- **TF (Term Frequency)**: How often a word appears in a document
- **IDF (Inverse Document Frequency)**: How rare/common a word is across all documents
- **TF-IDF**: TF × IDF (gives higher weight to important, distinctive words)

### Implementation

```python
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(
    max_features=10000,    # Keep top 10,000 words
    ngram_range=(1, 2),    # Use unigrams and bigrams
    min_df=2,              # Word must appear in at least 2 documents
    max_df=0.9,            # Ignore words in >90% of documents
    sublinear_tf=True      # Use logarithmic tf scaling
)

# Fit on training data
X_train = vectorizer.fit_transform(train['clean_text'])

# Transform test data (no fitting!)
X_test = vectorizer.transform(test['clean_text'])

print(f"Training features shape: {X_train.shape}")
# Output: (7613, 10000)
```

### N-gram Examples

**Unigrams (1-word):**
- "fire"
- "earthquake"
- "disaster"

**Bigrams (2-word):**
- "forest fire"
- "building collapse"
- "emergency services"

**Why N-grams?**
- Captures context ("not bad" vs "bad")
- Identifies phrases ("forest fire" vs separate "forest" and "fire")
- Improves classification accuracy

### Feature Importance

```python
# Get feature names
feature_names = vectorizer.get_feature_names_out()

# Get feature weights from model
coefficients = model.coef_[0]

# Create importance DataFrame
importance_df = pd.DataFrame({
    'feature': feature_names,
    'coefficient': coefficients
}).sort_values('coefficient', ascending=False)

# Top disaster indicators (positive coefficients)
print("Top Disaster Words:")
print(importance_df.head(20))

# Top non-disaster indicators (negative coefficients)
print("\nTop Non-Disaster Words:")
print(importance_df.tail(20))
```

---

## 📊 Exploratory Data Analysis

### 1. Target Distribution

```python
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(8, 6))
sns.countplot(x='target', data=train, palette='viridis')
plt.title('Disaster vs Non-Disaster Tweets', fontsize=16)
plt.xlabel('Target (0=Non-Disaster, 1=Disaster)')
plt.ylabel('Count')
plt.xticks([0, 1], ['Non-Disaster', 'Disaster'])
plt.show()

# Distribution
print(train['target'].value_counts())
# 0 (Non-Disaster): 4,342 (57.03%)
# 1 (Disaster):     3,271 (42.97%)
```

### 2. Tweet Length Analysis

```python
# Calculate tweet length
train['length'] = train['text'].apply(len)

plt.figure(figsize=(12, 6))
sns.histplot(data=train, x='length', hue='target', bins=50, kde=True)
plt.title('Tweet Length Distribution by Class', fontsize=16)
plt.xlabel('Tweet Length (characters)')
plt.ylabel('Frequency')
plt.legend(['Non-Disaster', 'Disaster'])
plt.show()

# Statistics
print("Disaster tweets:")
print(train[train['target']==1]['length'].describe())
print("\nNon-disaster tweets:")
print(train[train['target']==0]['length'].describe())
```

**Findings:**
- Disaster tweets: Average ~100 characters
- Non-disaster tweets: Average ~95 characters
- Slight difference, not a strong predictor alone

### 3. Word Cloud

```python
from wordcloud import WordCloud

# All tweets
text = " ".join(train['clean_text'])
wordcloud = WordCloud(width=800, height=400, 
                      background_color='white').generate(text)

plt.figure(figsize=(15, 8))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('Word Cloud - All Tweets', fontsize=16)
plt.show()

# Disaster tweets only
disaster_text = " ".join(train[train['target']==1]['clean_text'])
wordcloud_disaster = WordCloud(width=800, height=400,
                               background_color='white').generate(disaster_text)

plt.figure(figsize=(15, 8))
plt.imshow(wordcloud_disaster, interpolation='bilinear')
plt.axis('off')
plt.title('Word Cloud - Disaster Tweets', fontsize=16)
plt.show()
```

### 4. Top Common Words

```python
from collections import Counter

# Get all words
all_words = " ".join(train['clean_text']).split()
word_freq = Counter(all_words)

# Top 20 words
common_words = pd.DataFrame(
    word_freq.most_common(20),
    columns=['word', 'count']
)

plt.figure(figsize=(12, 8))
sns.barplot(x='count', y='word', data=common_words, palette='viridis')
plt.title('Top 20 Most Common Words', fontsize=16)
plt.xlabel('Frequency')
plt.ylabel('Word')
plt.tight_layout()
plt.show()
```

### 5. Keyword Analysis

```python
# Top keywords
plt.figure(figsize=(12, 8))
train['keyword'].value_counts().head(10).plot(kind='bar')
plt.title('Top 10 Keywords in Training Data', fontsize=16)
plt.xlabel('Keyword')
plt.ylabel('Frequency')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# Disaster rate by keyword
keyword_disaster_rate = train.groupby('keyword')['target'].mean().sort_values(ascending=False)
print("Keywords with highest disaster rate:")
print(keyword_disaster_rate.head(10))
```

### 6. Location Analysis

```python
# Top locations
plt.figure(figsize=(12, 8))
train['location'].value_counts().head(10).plot(kind='bar')
plt.title('Top 10 Locations', fontsize=16)
plt.xlabel('Location')
plt.ylabel('Count')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# Disaster rate by location
location_disaster_rate = train.groupby('location')['target'].mean()
print("Most disaster-prone locations:")
print(location_disaster_rate.sort_values(ascending=False).head(10))
```

### 7. Disaster vs Non-Disaster Words

```python
from collections import Counter

# Separate words by class
disaster_words = " ".join(train[train['target']==1]['clean_text']).split()
non_disaster_words = " ".join(train[train['target']==0]['clean_text']).split()

# Top words for each class
d_words = Counter(disaster_words).most_common(15)
nd_words = Counter(non_disaster_words).most_common(15)

# Visualize comparison
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Disaster words
df_disaster = pd.DataFrame(d_words, columns=['word', 'count'])
sns.barplot(x='count', y='word', data=df_disaster, ax=axes[0], color='red')
axes[0].set_title('Top 15 Disaster Words', fontsize=14)

# Non-disaster words
df_non_disaster = pd.DataFrame(nd_words, columns=['word', 'count'])
sns.barplot(x='count', y='word', data=df_non_disaster, ax=axes[1], color='green')
axes[1].set_title('Top 15 Non-Disaster Words', fontsize=14)

plt.tight_layout()
plt.show()
```

---

## 🤖 Model Architecture

### Logistic Regression

**Why Logistic Regression?**
- ✅ Fast training and prediction
- ✅ Interpretable coefficients
- ✅ Works well with TF-IDF features
- ✅ Good baseline for text classification
- ✅ Handles high-dimensional sparse data
- ✅ Probabilistic outputs

### Model Configuration

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(
    max_iter=1000,        # Maximum iterations for convergence
    solver='lbfgs',       # Optimization algorithm (default)
    C=1.0,                # Regularization strength (inverse)
    penalty='l2',         # L2 regularization
    random_state=42       # Reproducibility
)
```

### Hyperparameter Explanation

| Parameter | Value | Purpose |
|-----------|-------|---------|
| **max_iter** | 1000 | Ensures convergence with large dataset |
| **solver** | lbfgs | Efficient for large datasets |
| **C** | 1.0 | Regularization (higher = less regularization) |
| **penalty** | l2 | Ridge regularization prevents overfitting |
| **random_state** | 42 | Reproducible results |

### Training Pipeline

```python
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

# Prepare features
X = vectorizer.fit_transform(train['clean_text'])
y = train['target']

# Split for validation
X_train, X_val, y_train, y_val = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y  # Maintain class distribution
)

# Train model
model.fit(X_train, y_train)

# Validate
y_pred_val = model.predict(X_val)
val_f1 = f1_score(y_val, y_pred_val)

print(f"Validation F1 Score: {val_f1:.4f}")

# Train on full data for final submission
model.fit(X, y)
```

### Alternative Models (Experimentation)

```python
# Random Forest
from sklearn.ensemble import RandomForestClassifier
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)

# Naive Bayes (good for text)
from sklearn.naive_bayes import MultinomialNB
nb_model = MultinomialNB()

# SVM
from sklearn.svm import SVC
svm_model = SVC(kernel='linear', C=1.0)

# Compare models
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=100),
    'Naive Bayes': MultinomialNB(),
    'SVM': SVC(kernel='linear')
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    f1 = f1_score(y_val, y_pred)
    print(f"{name}: F1 = {f1:.4f}")
```

---

## 📈 Model Performance

### Evaluation Metrics

```python
from sklearn.metrics import (f1_score, accuracy_score, precision_score, 
                             recall_score, confusion_matrix, 
                             classification_report)

# Predictions
y_pred = model.predict(X_val)

# Calculate metrics
accuracy = accuracy_score(y_val, y_pred)
precision = precision_score(y_val, y_pred)
recall = recall_score(y_val, y_pred)
f1 = f1_score(y_val, y_pred)

print("Model Performance:")
print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
```

### Results

**Kaggle Competition Score: 0.80140 (F1 Score)**

**Validation Performance:**
| Metric | Score | Interpretation |
|--------|-------|----------------|
| **F1 Score** | ~0.78-0.80 | Balanced precision-recall |
| **Accuracy** | ~80-82% | Overall correctness |
| **Precision** | ~78-80% | Accuracy of disaster predictions |
| **Recall** | ~77-79% | Coverage of actual disasters |

**Leaderboard Position:**
- **Rank**: #274
- **Score**: 0.80140
- **Competition**: Getting Started - NLP

### Confusion Matrix

```python
cm = confusion_matrix(y_val, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Non-Disaster', 'Disaster'],
            yticklabels=['Non-Disaster', 'Disaster'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix', fontsize=16)
plt.show()

# Calculate rates
tn, fp, fn, tp = cm.ravel()
print(f"True Negatives: {tn}")
print(f"False Positives: {fp}")
print(f"False Negatives: {fn}")
print(f"True Positives: {tp}")
```

### Classification Report

```python
print("\nDetailed Classification Report:")
print(classification_report(y_val, y_pred,
                            target_names=['Non-Disaster', 'Disaster']))

#                  precision    recall  f1-score   support
#
#  Non-Disaster       0.81      0.84      0.82       869
#     Disaster        0.78      0.74      0.76       654
#
#     accuracy                           0.80      1523
```

### ROC Curve (Optional)

```python
from sklearn.metrics import roc_curve, auc

# Get probability predictions
y_prob = model.predict_proba(X_val)[:, 1]

# Calculate ROC curve
fpr, tpr, thresholds = roc_curve(y_val, y_prob)
roc_auc = auc(fpr, tpr)

# Plot
plt.figure(figsize=(10, 8))
plt.plot(fpr, tpr, color='darkorange', lw=2,
         label=f'ROC Curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.show()
```

---

## 📊 Visualizations

### 1. Feature Coefficients

```python
# Get top positive and negative coefficients
feature_names = vectorizer.get_feature_names_out()
coefficients = model.coef_[0]

# Top disaster indicators
top_disaster_idx = coefficients.argsort()[-20:][::-1]
top_disaster_words = [(feature_names[i], coefficients[i]) 
                      for i in top_disaster_idx]

# Top non-disaster indicators
top_non_disaster_idx = coefficients.argsort()[:20]
top_non_disaster_words = [(feature_names[i], coefficients[i]) 
                          for i in top_non_disaster_idx]

# Plot
fig, axes = plt.subplots(1, 2, figsize=(16, 8))

# Disaster words
df_dis = pd.DataFrame(top_disaster_words, columns=['word', 'coefficient'])
sns.barplot(x='coefficient', y='word', data=df_dis, ax=axes[0], color='red')
axes[0].set_title('Top 20 Disaster Indicators', fontsize=14)

# Non-disaster words
df_non = pd.DataFrame(top_non_disaster_words, columns=['word', 'coefficient'])
sns.barplot(x='coefficient', y='word', data=df_non, ax=axes[1], color='green')
axes[1].set_title('Top 20 Non-Disaster Indicators', fontsize=14)

plt.tight_layout()
plt.show()
```

**Top Disaster Words:**
- "wildfire", "hiroshima", "derailment"
- "armageddon", "quarantine", "outbreak"
- "evacuated", "aftershock", "typhoon"

**Top Non-Disaster Words:**
- "new", "song", "video"
- "love", "fashion", "body"
- "via", "check", "trending"

---

## 📤 Kaggle Submission

### Generate Submission File

```python
# Load test data
test = pd.read_csv('test.csv')

# Clean test data
test['clean_text'] = test['text'].apply(clean_text)

# Vectorize
X_test = vectorizer.transform(test['clean_text'])

# Predict
predictions = model.predict(X_test)

# Create submission DataFrame
submission = pd.DataFrame({
    'id': test['id'],
    'target': predictions
})

# Save to CSV
submission.to_csv('submission.csv', index=False)

print("Submission file created!")
print(f"Total predictions: {len(submission)}")
print(f"Predicted disaster rate: {submission['target'].mean():.2%}")
```

### Submit to Kaggle

**Option 1: Web Interface**
1. Go to [NLP Disaster Tweets Submit](https://www.kaggle.com/c/nlp-getting-started/submit)
2. Upload `submission.csv`
3. Add description: "Logistic Regression with TF-IDF"
4. Click "Make Submission"

**Option 2: Kaggle API**
```bash
kaggle competitions submit -c nlp-getting-started \
  -f submission.csv \
  -m "LR + TF-IDF: F1 = 0.80140"
```

### Submission Results

**🎉 Achievement: "Your First Entry! Welcome to the leaderboard!"**

**Score Details:**
- Public Score: **0.80140**
- Rank: **#274**
- Submission time: 14 seconds ago
- Model: Logistic Regression + TF-IDF

---

## 💡 Key Insights

### Text Patterns Discovered

1. **Disaster-Specific Vocabulary**
   - Explicit disaster words: "wildfire", "earthquake", "flood"
   - Severity indicators: "devastating", "emergency", "fatal"
   - Action words: "evacuate", "rescue", "shelter"

2. **Non-Disaster Patterns**
   - Metaphorical usage: "burning love", "explosive performance"
   - Entertainment: "disaster movie", "Armageddon film"
   - Casual language: "what a disaster" (mild inconvenience)

3. **Context Matters**
   - "Fire" alone is ambiguous
   - "Forest fire" + location = likely disaster
   - "Fire in my heart" = likely not disaster

4. **Keyword Reliability**
   - Some keywords are strong indicators
   - Others have mixed meaning
   - Context (surrounding words) crucial

5. **Location Information**
   - Often missing (33% null)
   - When present, can be helpful
   - Real disasters often mention specific places

### Model Insights

**What Works Well:**
- TF-IDF captures important disaster terminology
- Bigrams help with context ("forest fire")
- Logistic regression provides interpretable weights
- Simple pipeline, fast training/prediction

**Challenges:**
- Sarcasm and metaphors difficult
- Short tweets lack context
- Informal language and typos
- Ambiguous disaster words

**Improvement Opportunities:**
- Add keyword and location features
- Try deep learning (LSTM, BERT)
- Ensemble multiple models
- Handle negations better

---

## 🛠️ Technologies Used

### Core Technologies

| Technology | Purpose | Version |
|------------|---------|---------|
| **Python** | Programming language | 3.7+ |
| **Pandas** | Data manipulation | Latest |
| **NumPy** | Numerical computing | Latest |
| **Scikit-learn** | Machine learning | Latest |
| **Matplotlib** | Visualization | Latest |
| **Seaborn** | Statistical plots | Latest |
| **WordCloud** | Text visualization | Latest |
| **Jupyter** | Interactive development | Latest |

### Libraries & Functions

```python
# Data Processing
import pandas as pd
import numpy as np
import re
import string

# Machine Learning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (f1_score, accuracy_score, precision_score,
                             recall_score, confusion_matrix,
                             classification_report)

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter

# Utilities
import warnings
warnings.filterwarnings('ignore')
```

---

## 📂 Project Structure

```
Disaster-Tweets-NLP/
│
├── Natural_Language_Processing_with_Disaster_Tweets.ipynb
│   └── Main analysis and modeling notebook
│
├── train.csv
│   └── Training dataset (7,613 tweets)
│
├── test.csv
│   └── Test dataset (3,263 tweets)
│
├── submission.csv
│   └── Predictions (Score: 0.80140, Rank: #274)
│
├── visualizations/
│   ├── target_distribution.png
│   ├── tweet_length.png
│   ├── word_cloud.png
│   ├── top_words.png
│   ├── feature_importance.png
│   └── confusion_matrix.png
│
├── models/
│   └── logistic_regression_model.pkl
│
├── requirements.txt
│   └── Python dependencies
│
└── README.md
    └── Project documentation (this file)
```

---

## 🔮 Future Improvements

### Model Enhancements
- [ ] Try BERT/RoBERTa for better context
- [ ] LSTM/GRU for sequence modeling
- [ ] Ensemble multiple models
- [ ] Use word embeddings (Word2Vec, GloVe)
- [ ] Try transformer models
- [ ] Hyperparameter tuning (GridSearch)

### Feature Engineering
- [ ] Use keyword as additional feature
- [ ] Location embedding
- [ ] Tweet metadata (length, mentions, hashtags)
- [ ] Sentiment analysis features
- [ ] Named Entity Recognition
- [ ] Part-of-speech tagging

### Text Processing
- [ ] Better handling of hashtags
- [ ] Emoji to text conversion
- [ ] Spell correction
- [ ] Lemmatization/Stemming
- [ ] Stop word removal experimentation
- [ ] Handle negations explicitly

### Analysis
- [ ] Error analysis on misclassifications
- [ ] LIME/SHAP for explainability
- [ ] Cross-validation with multiple folds
- [ ] Learning curves
- [ ] Threshold optimization

### Deployment
- [ ] Flask API for predictions
- [ ] Streamlit dashboard
- [ ] Real-time tweet classification
- [ ] Docker containerization
- [ ] Web scraper for live tweets

---

## 📚 Lessons Learned

### Technical Lessons

1. **Text Preprocessing is Crucial**
   - URL and HTML removal important
   - Lowercasing standardizes text
   - Punctuation removal helps with matching
   - Balance between cleaning and losing information

2. **TF-IDF Works Well**
   - Simple yet effective for text
   - Handles high dimensionality
   - Interpretable features
   - Good baseline before deep learning

3. **N-grams Capture Context**
   - Unigrams alone miss context
   - Bigrams significantly improve performance
   - Trigrams may add noise with small dataset
   - (1,2) is good balance

4. **F1 Score Matters**
   - Accuracy can be misleading with imbalanced data
   - F1 balances precision and recall
   - Important for real-world disaster detection
   - One misclassified disaster could be costly

### NLP Insights

1. **Context is Everything**
   - Same word has different meanings
   - Surrounding words provide context
   - Metaphors are challenging
   - Sarcasm detection is hard

2. **Data Quality**
   - Tweets are noisy (typos, slang)
   - Missing location/keyword common
   - Short text = less context
   - Informal language patterns

3. **Domain Knowledge Helps**
   - Understanding disaster terminology
   - Knowing common metaphors
   - Recognizing news vs entertainment
   - Geographic awareness

---

## 🐛 Troubleshooting

### Common Issues

#### Issue 1: Encoding Errors
**Problem:** UnicodeDecodeError when reading CSV

**Solution:**
```python
train = pd.read_csv('train.csv', encoding='utf-8')
# Or try
train = pd.read_csv('train.csv', encoding='latin-1')
```

#### Issue 2: Memory Error with Large Vocabulary
**Problem:** Out of memory with TF-IDF

**Solution:**
```python
# Reduce max_features
vectorizer = TfidfVectorizer(
    max_features=5000,  # Reduce from 10000
    ngram_range=(1, 1)  # Use only unigrams
)
```

#### Issue 3: Model Not Converging
**Problem:** "ConvergenceWarning: lbfgs failed to converge"

**Solution:**
```python
model = LogisticRegression(
    max_iter=2000,  # Increase iterations
    solver='saga'   # Try different solver
)
```

#### Issue 4: Overfitting
**Problem:** High train accuracy, low test accuracy

**Solution:**
```python
# Add regularization
model = LogisticRegression(
    C=0.1,  # Stronger regularization
    max_iter=1000
)

# Or reduce features
vectorizer = TfidfVectorizer(
    max_features=5000,
    max_df=0.8,  # Ignore very common words
    min_df=3     # Ignore very rare words
)
```

---

## 🤝 Contributing

Contributions welcome! Ways to help:

1. **Fork the repository**
2. **Create feature branch**
   ```bash
   git checkout -b feature/Improvement
   ```
3. **Make changes**
   - Try new models
   - Improve preprocessing
   - Add visualizations
4. **Commit and push**
   ```bash
   git commit -m 'Add: Feature improvement'
   git push origin feature/Improvement
   ```
5. **Open Pull Request**

### Contribution Ideas
- Implement BERT/transformers
- Add emoji handling
- Create interactive dashboard
- Improve text cleaning
- Add ensemble methods
- Implement LIME explainability

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

**Competition Data:** Subject to [Kaggle Competition Rules](https://www.kaggle.com/c/nlp-getting-started/rules)

---

## 📧 Contact & Connect

### Author

**Gururaj Krishna Sharma**

- 📧 Email: [guruuu2468@gmail.com](mailto:guruuu2468@gmail.com)
- 💼 LinkedIn: [Gururaj Krishna Sharma](https://www.linkedin.com/in/gururaj-krishna-sharma)
- 💻 GitHub: [@CODERGURU26](https://github.com/CODERGURU26)
- 🏆 Kaggle: [Gururaj Krishna Sharma](https://www.kaggle.com/gururajkrishna) | Rank #274

---

## 🌟 Acknowledgments

- **Kaggle** for hosting this excellent NLP competition
- **Scikit-learn** team for powerful ML tools
- **Twitter** for providing valuable real-time data
- **NLP Community** for research and resources
- **Emergency responders** who inspired this work

---

## 📚 Additional Resources

### Learn More
- [Scikit-learn Text Feature Extraction](https://scikit-learn.org/stable/modules/feature_extraction.html)
- [TF-IDF Explained](https://en.wikipedia.org/wiki/Tf%E2%80%93idf)
- [Kaggle NLP Tutorial](https://www.kaggle.com/learn/natural-language-processing)
- [Text Preprocessing Guide](https://www.analyticsvidhya.com/blog/2021/06/text-preprocessing-in-nlp-with-python-codes/)

### Competition Resources
- [Discussion Forum](https://www.kaggle.com/c/nlp-getting-started/discussion)
- [Public Notebooks](https://www.kaggle.com/c/nlp-getting-started/notebooks)
- [Data Description](https://www.kaggle.com/c/nlp-getting-started/data)

---

## 🎯 Competition Statistics

- **Participants**: 1,000+ teams
- **Submissions**: 10,000+ submissions
- **Type**: Binary Text Classification
- **Prize**: Knowledge Competition
- **Difficulty**: Beginner to Intermediate
- **My Score**: **0.80140** (80.14% F1)
- **My Rank**: **#274**

---

**⭐ If you find this project helpful, please give it a star!**

**🔔 Watch this repository for updates!**

---

*Last Updated: February 2026*

**Happy Classifying! 🐦📊**

**Remember:** Every tweet could save a life! 🚨
