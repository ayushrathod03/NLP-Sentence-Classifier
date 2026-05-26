import torch
import torch.nn as nn

class SoftmaxRegression(nn.Module):
    """
    Softmax Regression (Multinomial Logistic Regression) model.
    A single linear layer mapping input features (vocabulary representation) to class logits.
    """
    def __init__(self, vocab_size: int, num_classes: int):
        super(SoftmaxRegression, self).__init__()
        self.linear = nn.Linear(vocab_size, num_classes)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Input shape: [batch_size, vocab_size]
        Output shape: [batch_size, num_classes]
        """
        return self.linear(x)

    def get_feature_importance(self, vocab, class_names: list[str]):
        """
        Extracts the weights associated with each word in the vocabulary for each class.
        This provides direct model interpretability.
        Returns a dictionary mapping class name to list of (word, weight) sorted by weight.
        """
        weights = self.linear.weight.data # Shape: [num_classes, vocab_size]
        importance = {}
        
        for class_idx, class_name in enumerate(class_names):
            class_weights = weights[class_idx].cpu().numpy()
            word_weights = []
            
            for idx, weight in enumerate(class_weights):
                word = vocab.get_word(idx)
                # Ignore special tokens in key weights explanation
                if word not in [vocab.pad_token, vocab.unk_token]:
                    word_weights.append((word, float(weight)))
                    
            # Sort weights descending for positive impact, ascending for negative impact
            word_weights.sort(key=lambda x: x[1], reverse=True)
            importance[class_name] = word_weights
            
        return importance


class MultiLayerPerceptron(nn.Module):
    """
    A multi-layer feedforward neural network (MLP) for text classification.
    Includes a hidden layer with ReLU activation, Batch Normalization, and Dropout.
    """
    def __init__(self, vocab_size: int, hidden_dim: int, num_classes: int, dropout_prob: float = 0.3):
        super(MultiLayerPerceptron, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(vocab_size, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_dim, num_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Input shape: [batch_size, vocab_size]
        Output shape: [batch_size, num_classes]
        """
        return self.network(x)
