import os
import sys
import torch
import unittest

# Ensure the root project directory is in the path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessing import clean_text, tokenize, Vocabulary, TextVectorizer
from src.model import SoftmaxRegression, MultiLayerPerceptron
from src.train import SentenceDataset

class TestNLPPipeline(unittest.TestCase):
    
    def setUp(self):
        self.texts = [
            "Apple announced a new laptop with an fast processor.",
            "The stock market gained ground after the inflation report.",
            "Football team won the final match last night.",
            "Doctors recommend healthy diet and exercise."
        ]
        self.labels = ["tech", "finance", "sports", "health"]
        
    def test_text_cleaning(self):
        text = "Hello, World! This is an NLP model... 123."
        cleaned = clean_text(text)
        self.assertEqual(cleaned, "hello world this is an nlp model 123")
        
    def test_tokenization(self):
        text = "Deep learning is fun."
        tokens = tokenize(text)
        self.assertEqual(tokens, ["deep", "learning", "is", "fun"])
        
    def test_vocabulary(self):
        vocab = Vocabulary(min_freq=1)
        vocab.build_vocab(self.texts)
        
        # Test vocabulary size is positive
        self.assertTrue(len(vocab) > 2)
        # Test special tokens
        self.assertEqual(vocab.get_word(0), "<pad>")
        self.assertEqual(vocab.get_word(1), "<unk>")
        
        # Test word mapping
        idx = vocab.get_index("apple")
        self.assertNotEqual(idx, 1) # Should not be unk
        
        unk_idx = vocab.get_index("nonexistentword")
        self.assertEqual(unk_idx, 1) # Should be unk
        
    def test_vectorizer(self):
        vocab = Vocabulary(min_freq=1)
        vocab.build_vocab(self.texts)
        vectorizer = TextVectorizer(vocab)
        
        # Test BoW vector shape
        tokens = tokenize("new laptop stock")
        vector = vectorizer.vectorize_bow(tokens)
        self.assertEqual(vector.shape, (len(vocab),))
        
        # Test TF-IDF vector shape
        vectorizer.compute_idf(self.texts)
        tfidf_vector = vectorizer.vectorize_tfidf(tokens)
        self.assertEqual(tfidf_vector.shape, (len(vocab),))
        
    def test_models(self):
        vocab_size = 50
        num_classes = 4
        
        # Softmax Regression shape test
        sr_model = SoftmaxRegression(vocab_size, num_classes)
        dummy_input = torch.randn(2, vocab_size) # Batch size of 2
        outputs = sr_model(dummy_input)
        self.assertEqual(outputs.shape, (2, num_classes))
        
        # MLP shape test
        mlp_model = MultiLayerPerceptron(vocab_size, hidden_dim=16, num_classes=num_classes)
        outputs_mlp = mlp_model(dummy_input)
        self.assertEqual(outputs_mlp.shape, (2, num_classes))

if __name__ == "__main__":
    unittest.main()
