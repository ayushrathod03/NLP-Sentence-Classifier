import re
from collections import Counter
import torch

def clean_text(text: str) -> str:
    """
    Cleans the input text by converting to lowercase and removing special characters/punctuation.
    """
    # Convert to lowercase
    text = text.lower()
    # Remove punctuation and special characters, keep alphanumeric and spaces
    text = re.sub(r"[^\w\s]", "", text)
    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize(text: str) -> list[str]:
    """
    Splits the cleaned text into individual word tokens.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return []
    return cleaned.split(" ")

class Vocabulary:
    """
    Builds and manages a vocabulary mapping words to indices, including out-of-vocabulary words.
    """
    def __init__(self, min_freq: int = 1):
        self.min_freq = min_freq
        self.unk_token = "<unk>"
        self.pad_token = "<pad>"
        self.word2idx = {}
        self.idx2word = {}
        
    def build_vocab(self, texts: list[str]):
        """
        Builds the vocabulary from a list of raw texts.
        """
        word_counts = Counter()
        for text in texts:
            tokens = tokenize(text)
            word_counts.update(tokens)
            
        # Add special tokens first
        self.word2idx[self.pad_token] = 0
        self.word2idx[self.unk_token] = 1
        
        idx = 2
        for word, freq in word_counts.items():
            if freq >= self.min_freq:
                self.word2idx[word] = idx
                idx += 1
                
        self.idx2word = {i: w for w, i in self.word2idx.items()}
        
    def __len__(self):
        return len(self.word2idx)
        
    def get_index(self, word: str) -> int:
        """
        Returns the index of the word, or the <unk> index if the word is not in the vocabulary.
        """
        return self.word2idx.get(word, self.word2idx[self.unk_token])
        
    def get_word(self, idx: int) -> str:
        """
        Returns the word string corresponding to the given index.
        """
        return self.idx2word.get(idx, self.unk_token)


class TextVectorizer:
    """
    Converts tokenized text into PyTorch tensors using Bag-of-Words (BoW) or TF-IDF.
    """
    def __init__(self, vocab: Vocabulary):
        self.vocab = vocab
        self.vocab_size = len(vocab)
        self.idf = None # Will be computed if TF-IDF is used

    def compute_idf(self, corpus_texts: list[str]):
        """
        Computes the Inverse Document Frequency (IDF) for all words in the vocabulary.
        Formula: IDF(w) = ln(1 + N / (1 + DF(w)))
        """
        import math
        N = len(corpus_texts)
        df_counts = Counter()
        
        for text in corpus_texts:
            tokens = set(tokenize(text))
            for word in tokens:
                if word in self.vocab.word2idx:
                    df_counts[word] += 1
                    
        self.idf = torch.zeros(self.vocab_size)
        # Set default IDF for special tokens
        default_idf = math.log(1 + N)
        self.idf.fill_(default_idf)
        
        for word, idx in self.vocab.word2idx.items():
            df = df_counts.get(word, 0)
            # IDF with smoothing
            self.idf[idx] = math.log(1 + N / (1 + df))

    def vectorize_bow(self, tokens: list[str]) -> torch.Tensor:
        """
        Encodes a list of tokens into a Bag-of-Words count vector.
        Returns a 1D tensor of shape [vocab_size].
        """
        vector = torch.zeros(self.vocab_size)
        for token in tokens:
            idx = self.vocab.get_index(token)
            vector[idx] += 1.0
        return vector

    def vectorize_tfidf(self, tokens: list[str]) -> torch.Tensor:
        """
        Encodes a list of tokens into a TF-IDF vector.
        Returns a 1D tensor of shape [vocab_size].
        """
        if self.idf is None:
            raise ValueError("IDF weights have not been computed. Run compute_idf first.")
            
        vector = torch.zeros(self.vocab_size)
        counts = Counter(tokens)
        total_tokens = len(tokens)
        
        if total_tokens == 0:
            return vector
            
        for token, count in counts.items():
            idx = self.vocab.get_index(token)
            tf = count / total_tokens
            vector[idx] = tf * self.idf[idx]
            
        return vector

    def transform(self, text: str, method: str = "bow") -> torch.Tensor:
        """
        Vectorizes a single raw sentence.
        """
        tokens = tokenize(text)
        if method == "tfidf":
            return self.vectorize_tfidf(tokens)
        return self.vectorize_bow(tokens)
