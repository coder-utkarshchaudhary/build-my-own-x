import numpy as np
from utils.activations import relu, leaky_relu, tanh, softmax, sigmoid

class FFN:
    def __init__(self, B: int, T: int, d_emb: int, hidden_dims: list[int], activations: list[str]):
        self.batch = B
        self.seq_len = T
        self.d_emb = d_emb
        self.layers = 1+len(hidden_dims)

        self.nn = [(None, None) for _ in range(1+len(hidden_dims))]
        dim_list = [self.d_emb]+hidden_dims+[self.d_emb]
        for i in range(len(dim_list)-1):
            self.nn[i][0] = np.zeros(shape=(dim_list[i], dim_list[i+1]))
            self.nn[i][1] = np.zeros(shape=(dim_list[i+1]))
        
        self.activations = activations

        # [64, 128, 32]
        # nn = [(n,n),(n,n),(n,n),(n,n)]
        # dim_list = [512, 64, 128, 32, 512]
        # i = 0, 1, 2, 3
    
    def forward(self, X: np.ndarray) -> np.ndarray | float:
        for i in range(self.layers):
            y_hat = self.activations[i](X @ self.nn[i][0] + self.nn[i][1])
            X = y_hat
    
    def backward(self):
        pass # TODO: Implement the backprop for FFN layer