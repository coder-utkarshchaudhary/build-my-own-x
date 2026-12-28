import numpy as np

class LayerNorm:
    def __init__(self, B: int, T: int, d_emb: int, gamma: np.ndarray, beta: np.ndarray, epsilon: float = 1e-9):
        self.batch = B
        self.seq_len = T
        self.d_emb = d_emb

        self.gamma = gamma
        self.beta = beta

        self.epsilon = epsilon

    def forward(self, X: np.ndarray) -> np.ndarray:
        mu = np.mean(X, axis=-1)
        var = np.var(X, axis=-1)
        standardized = (X-mu)/np.sqrt(var + self.epsilon)

        X_cap = self.gamma * standardized + self.beta
        return X_cap
    
    def backward(self):
        pass # TODO: Write the backprop for layer norm