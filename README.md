# 📰 Fake News Detection using LSTM

## 📌 Overview
This project builds a Deep Learning-based Fake News Detection system using an LSTM (Long Short-Term Memory) neural network.  
It classifies news articles as Real (1) or Fake (0) by analyzing textual content.

The model is trained on combined datasets of real and fake news, with preprocessing and tokenization applied before feeding data into the neural network.

---

## 🚀 Features
- Combines real and fake news datasets
- Text preprocessing & cleaning
- Tokenization and sequence padding
- LSTM-based deep learning model
- Training visualization (accuracy & loss)
- Model saving for reuse

---

## 📂 Dataset
The project uses two CSV files:
- `fake.csv` → Fake news articles
- `true.csv` → Real news articles

### Dataset Processing:
- Labeling:
  - `0` → Fake news  
  - `1` → Real news  
- Columns like `subject` and `date` are removed
- Datasets are merged and shuffled

---

## 🧹 Data Preprocessing

### Steps:
1. Convert text to lowercase  
2. Remove special characters  
3. Remove extra spaces  
4. Combine:
   - `title + text` → `cleaned_text`

---

## 🔤 Tokenization & Padding

- Vocabulary size: `10,000`
- Max sequence length: `500`
- Unknown words handled using `<OOV>` token

Text is converted into numerical sequences and padded to fixed length before training.

---

## 🧠 Model Architecture

Input Layer (500 tokens)  
↓  
Embedding Layer (10,000 × 128)  
↓  
LSTM Layer (100 units)  
↓  
Dropout (0.3)  
↓  
Dense Layer (64, ReLU)  
↓  
Dropout (0.3)  
↓  
Output Layer (1, Sigmoid)

### Key Points:
- Embedding Layer converts words into dense vectors
- LSTM Layer captures sequential dependencies in text
- Dropout prevents overfitting
- Sigmoid Output for binary classification

---

## ⚙️ Training Configuration

- Batch size: `32`
- Epochs: `10`
- Train/Test Split: `80% / 20%`
- Loss Function: Binary Crossentropy
- Optimizer: Adam
- Metrics: Accuracy

---

## 📈 Results Visualization

The model plots:
- Training vs Validation Accuracy
- Training vs Validation Loss

This helps evaluate:
- Overfitting
- Model performance trends

---

## 💾 Model Saving

The trained model is saved as:
