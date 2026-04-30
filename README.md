Fake News Detection using LSTM
Overview

This project implements a deep learning-based fake news detection system using an LSTM (Long Short-Term Memory) neural network. The model classifies news articles as real (1) or fake (0) based on textual content.

The system combines datasets of real and fake news, applies preprocessing and tokenization, and trains an LSTM model for binary classification.

Features
Combines real and fake news datasets
Performs text preprocessing and cleaning
Converts text into numerical sequences using tokenization
Uses an LSTM-based neural network for classification
Visualizes training and validation performance
Saves the trained model for future use
Dataset

The project uses two datasets:

fake.csv for fake news articles
true.csv for real news articles
Dataset Processing
Assigns labels:
0 for fake news
1 for real news
Removes unnecessary columns such as subject and date
Merges and shuffles both datasets
Data Preprocessing
Steps
Convert text to lowercase
Remove special characters
Remove extra whitespace
Combine title and text into a single field
Tokenization and Padding
Vocabulary size: 10,000
Maximum sequence length: 500
Uses an out-of-vocabulary token for unknown words

Text is converted into sequences and padded to ensure uniform input size.

Model Architecture

Input Layer (sequence length: 500)
→ Embedding Layer (vocabulary size: 10,000, output dimension: 128)
→ LSTM Layer (100 units)
→ Dropout (0.3)
→ Dense Layer (64 units, ReLU activation)
→ Dropout (0.3)
→ Output Layer (1 unit, Sigmoid activation)

Training Configuration
Batch size: 32
Epochs: 10
Train-test split: 80/20
Loss function: Binary Crossentropy
Optimizer: Adam
Evaluation metric: Accuracy
Results Visualization

The model generates plots for:

Training and validation accuracy
Training and validation loss

These plots help evaluate model performance and detect overfitting.

Model Saving

The trained model is saved as:

fake_news_model.keras

To load the model:

from tensorflow.keras.models import load_model
model = load_model("fake_news_model.keras")
How to Run
1. Install Dependencies
pip install tensorflow pandas numpy scikit-learn matplotlib
2. Prepare Dataset

Ensure the dataset is structured as:

Fake_News Detection/
    ├── fake.csv
    └── true.csv
3. Run the Notebook

Execute all cells in the notebook sequentially.

Future Improvements
Use Bidirectional LSTM
Experiment with GRU or transformer-based models such as BERT
Expand dataset for better generalization
Deploy as a web application
Perform hyperparameter tuning
