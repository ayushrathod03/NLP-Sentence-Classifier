# NLP LAB: Sentence Classification Sandbox

An interactive sentence classification model builder and visualizer built with **PyTorch** and **FastAPI**. It includes custom text preprocessing (Bag-of-Words and TF-IDF) and implementations of Softmax Regression and Multi-Layer Perceptrons (MLPs), wrapped in a warm, minimalist editorial UI sandbox.

---

## 🛠️ Features

* **Custom Tokenization & Vocab Builder**: Natural language text preprocessing, punctuation stripping, and dictionary index mapping written from scratch.
* **PyTorch Model Architectures**:
  * **Softmax Regression**: Fully explainable linear baseline mapping words to classification scores.
  * **Multi-Layer Perceptron (MLP)**: Feedforward neural network with hidden layers, ReLU activation, batch normalization, and dropout.
* **Native Evaluation Metrics**: Precision, recall, support, F1-scores, and confusion matrices computed using NumPy (scikit-learn is not required).
* **Interactive Sandbox UI**:
  * Real-time training loss and accuracy trendlines plotted via Chart.js.
  * Live hyperparameter sliders (learning rate, weight decay, epochs, optimizers).
  * **Word Association weight explainer**: Inspect parameters coefficients directly to see what words trigger or inhibit category decisions.
  * **Inference Playground**: Type custom sentences and inspect confidence scores.

---

## 📦 Tech Stack

* **Deep Learning Framework**: PyTorch
* **Data Processing**: NumPy, Pandas
* **Backend API**: FastAPI, Uvicorn
* **Frontend Design**: Vanilla CSS (Warm Minimalist Sand & Charcoal Editorial Style), Vanilla JS, Chart.js

---

## 🚀 Getting Started

### 1. Prerequisites
Ensure you have **Python 3.9+** installed.

### 2. Clone the Repository
```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPO-NAME.git
cd YOUR-REPO-NAME
```

### 3. Install Dependencies
Install requirements (uses CPU PyTorch for lightweight downloading):
```bash
python -m pip install -r requirements.txt
```

### 4. Generate Dataset
Build the 1,400 item classification corpus (Tech, Sports, Finance, Health categories):
```bash
python data/generate_dataset.py
```

### 5. Launch the Sandbox
Start the FastAPI server:
```bash
python run.py
```

Now open your web browser and go to:
👉 **[http://localhost:8000](http://localhost:8000)**

---

## 🧪 Running Unit Tests
To execute the automated pipeline testing:
```bash
python -m unittest tests/test_pipeline.py
```

---

## 📁 Project Structure

```
├── data/
│   ├── generate_dataset.py        # Sentence corpus generation script
│   └── dataset.json               # Generated corpus database
├── src/
│   ├── preprocessing.py           # Custom Tokenizer, Vocab, and Vectorizer
│   ├── model.py                   # PyTorch models definitions
│   ├── train.py                   # Custom PyTorch training loops & native metrics
│   ├── app.py                     # FastAPI backend endpoints
│   └── static/                    # Frontend assets
│       ├── css/style.css          # Sand & Charcoal Editorial styles
│       ├── js/app.js              # Chart plotting & API integrations
│       └── index.html             # Client dashboard layout
├── tests/
│   └── test_pipeline.py           # Unit tests
├── requirements.txt               # Dependencies
├── .gitignore                     # Git tracking exclusions
├── README.md                      # Documentation
└── run.py                         # Startup runner script
```
