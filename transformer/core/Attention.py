import numpy as np
from utils.activations import softmax

class BidirectionalAttention:
    def __init__(self, B: int, T: int, d_emb: int, d_model: int):
        self.batch = B
        self.seq_len = T
        self.d_emb = d_emb
        self.d_model = d_model

        # TODO: will be adding biases later
        self.W_k = np.random.random(size=(d_emb, d_model))
        self.W_q = np.random.random(size=(d_emb, d_model))
        self.W_v = np.random.random(size=(d_emb, d_model))

        self.W_o = np.random.random(size=(d_model, d_emb))

    def forward(self, X: np.ndarray) -> np.ndarray:
        key = X @ self.W_k
        query = X @ self.W_q
        value = X @ self.W_v

        attention = softmax((query @ key.T)/np.sqrt(self.d_model)) @ value

        return attention @ self.W_o

class CausalAttention:
    def __init__(self, B: int, T: int, d_emb: int, d_model: int):
        self.batch = B
        self.seq_len = T
        self.d_emb = d_emb
        self.d_model = d_model

        # TODO: will be adding biases later
        self.W_k = np.random.random(size=(d_emb, d_model))
        self.W_q = np.random.random(size=(d_emb, d_model))
        self.W_v = np.random.random(size=(d_emb, d_model))

        self.W_o = np.random.random(size=(d_model, d_emb))

    def forward(self, X: np.ndarray) -> np.ndarray:
        key = X @ self.W_k
        query = X @ self.W_q
        value = X @ self.W_v

        query_x_key = query @ key.T
        for i in range(self.seq_len):
            for j in range(i+1, self.seq_len):
                query_x_key = np.inf

        attention = softmax((query_x_key)/np.sqrt(self.d_model)) @ value

        return attention @ self.W_o