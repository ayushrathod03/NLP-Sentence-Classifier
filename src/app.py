import os
import json
import random
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

from src.preprocessing import Vocabulary, TextVectorizer
from src.model import SoftmaxRegression, MultiLayerPerceptron
from src.train import SentenceDataset, train_model, evaluate_model

app = FastAPI(
    title="NLP Sentence Classification Model API",
    description="Backend API for training and evaluating an NLP sentence classifier.",
    version="1.0.0"
)

# Global State Container
class ModelManager:
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.vocab = None
        self.label_to_idx = {
            "tech": 0,
            "sports": 1,
            "finance": 2,
            "health": 3
        }
        self.idx_to_label = {v: k for k, v in self.label_to_idx.items()}
        self.dataset = []
        self.model_type = None
        self.vectorization_method = None
        self.is_trained = False
        
        # Load dataset on startup
        self.load_dataset()

    def load_dataset(self):
        dataset_path = os.path.join("data", "dataset.json")
        if os.path.exists(dataset_path):
            with open(dataset_path, "r") as f:
                self.dataset = json.load(f)
        else:
            self.dataset = []

    def get_dataset_stats(self):
        if not self.dataset:
            return {"total_samples": 0, "class_distribution": {}, "samples": []}
            
        class_counts = {}
        for item in self.dataset:
            lbl = item["label"]
            class_counts[lbl] = class_counts.get(lbl, 0) + 1
            
        # Get random sample from each class
        samples_by_class = {}
        for item in self.dataset:
            lbl = item["label"]
            if lbl not in samples_by_class:
                samples_by_class[lbl] = []
            if len(samples_by_class[lbl]) < 3:
                samples_by_class[lbl].append(item["text"])
                
        return {
            "total_samples": len(self.dataset),
            "class_distribution": class_counts,
            "samples": samples_by_class
        }

manager = ModelManager()

# Input Models for API Request
class TrainParams(BaseModel):
    model_type: str = Field(default="softmax_regression", description="Either 'softmax_regression' or 'mlp'")
    vectorization_method: str = Field(default="bow", description="Either 'bow' or 'tfidf'")
    epochs: int = Field(default=20, ge=1, le=100)
    learning_rate: float = Field(default=0.05, ge=0.0001, le=2.0)
    weight_decay: float = Field(default=0.0001, ge=0.0, le=0.1)
    optimizer: str = Field(default="adam", description="Either 'adam' or 'sgd'")
    hidden_dim: int = Field(default=32, ge=4, le=512)
    split_ratio: float = Field(default=0.8, ge=0.5, le=0.95)

class PredictionRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)


@app.get("/api/dataset/info")
async def get_dataset_info():
    """
    Returns statistical details and sample sentences from the corpus.
    """
    # Reload dataset in case it was updated or generated
    manager.load_dataset()
    if not manager.dataset:
        raise HTTPException(status_code=400, detail="Dataset file not found or empty. Please run dataset generator first.")
    return manager.get_dataset_stats()


@app.post("/api/train")
async def train_classifier(params: TrainParams):
    """
    Triggers model training with chosen hyperparameters and vectorization options.
    """
    manager.load_dataset()
    if not manager.dataset:
        raise HTTPException(status_code=400, detail="Dataset not loaded.")
        
    random.seed(42)
    torch.manual_seed(42)
    
    # Shuffle and split dataset
    data = list(manager.dataset)
    random.shuffle(data)
    
    split_idx = int(len(data) * params.split_ratio)
    train_data = data[:split_idx]
    val_data = data[split_idx:]
    
    train_texts = [d["text"] for d in train_data]
    train_labels = [d["label"] for d in train_data]
    val_texts = [d["text"] for d in val_data]
    val_labels = [d["label"] for d in val_data]
    
    # Build vocabulary on training set only (prevents data leakage)
    vocab = Vocabulary(min_freq=1)
    vocab.build_vocab(train_texts)
    
    # Setup Vectorizer
    vectorizer = TextVectorizer(vocab)
    if params.vectorization_method == "tfidf":
        vectorizer.compute_idf(train_texts)
        
    # Datasets and Loaders
    train_dataset = SentenceDataset(train_texts, train_labels, manager.label_to_idx, vectorizer, method=params.vectorization_method)
    val_dataset = SentenceDataset(val_texts, val_labels, manager.label_to_idx, vectorizer, method=params.vectorization_method)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    
    # Initialize Model
    vocab_size = len(vocab)
    num_classes = len(manager.label_to_idx)
    
    if params.model_type == "mlp":
        model = MultiLayerPerceptron(vocab_size, params.hidden_dim, num_classes)
    else:
        model = SoftmaxRegression(vocab_size, num_classes)
        
    # Train
    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=params.epochs,
        lr=params.learning_rate,
        weight_decay=params.weight_decay,
        optimizer_name=params.optimizer,
        device="cpu"
    )
    
    # Evaluate
    eval_results = evaluate_model(model, val_loader, list(manager.label_to_idx.keys()), device="cpu")
    
    # Save to global manager
    manager.model = model
    manager.vectorizer = vectorizer
    manager.vocab = vocab
    manager.model_type = params.model_type
    manager.vectorization_method = params.vectorization_method
    manager.is_trained = True
    
    # Prepare details response
    response = {
        "history": history,
        "metrics": {
            "accuracy": eval_results["accuracy"],
            "confusion_matrix": eval_results["confusion_matrix"],
            "report": eval_results["report"]
        },
        "vocab_size": vocab_size,
        "feature_importance": None
    }
    
    # Extract feature weights if it's Softmax Regression
    if params.model_type == "softmax_regression":
        importance = model.get_feature_importance(vocab, list(manager.label_to_idx.keys()))
        # Get top 15 words for each class (both positive and negative weights)
        feature_imp_filtered = {}
        for cls, word_weights in importance.items():
            positives = word_weights[:15]
            negatives = word_weights[-15:]
            feature_imp_filtered[cls] = {
                "top_positive": positives,
                "top_negative": list(reversed(negatives)) # Sort from most negative to least
            }
        response["feature_importance"] = feature_imp_filtered
        
    return response


@app.post("/api/predict")
async def predict_sentence(request: PredictionRequest):
    """
    Performs classification inference on a user-provided sentence.
    """
    if not manager.is_trained:
        raise HTTPException(status_code=400, detail="Model has not been trained yet. Please train the model first.")
        
    # Vectorize input sentence
    vector = manager.vectorizer.transform(request.text, method=manager.vectorization_method)
    # Add batch dimension [1, vocab_size]
    vector = vector.unsqueeze(0)
    
    manager.model.eval()
    with torch.no_grad():
        logits = manager.model(vector)
        # Apply Softmax to get probabilities
        probabilities = torch.softmax(logits, dim=1).squeeze(0).numpy()
        
    predictions = []
    for idx, prob in enumerate(probabilities):
        label = manager.idx_to_label[idx]
        predictions.append({
            "class": label,
            "probability": float(prob)
        })
        
    # Sort by probability descending
    predictions.sort(key=lambda x: x["probability"], reverse=True)
    return {
        "text": request.text,
        "predictions": predictions
    }


# Serve Static files (Front-end SPA)
# We will create the UI inside src/static/
@app.get("/")
async def get_index():
    return FileResponse(os.path.join("src", "static", "index.html"))

# Mount static folder for CSS/JS
app.mount("/static", StaticFiles(directory=os.path.join("src", "static")), name="static")
