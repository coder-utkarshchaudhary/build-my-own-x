import numpy as np

class SinusoidalPositionalEncodings:
    def __init__(self, T_max: int, d_emb: int):
        self.T_max = T_max
        self.d_emb = d_emb
        self.pos_enc = np.zeros(shape=(self.T_max, self.d_emb))
        self.encode_positions()

    def encode_positions(self) -> None:
        for pos in range(self.T_max):
            for i in range(self.d_emb//2):
                even = np.sin(pos/(10**4)**(2*i/self.d_emb))
                odd = np.cos(pos/(10**4)**(2*i/self.d_emb))
                self.pos_enc[pos, 2*i] = even
                self.pos_enc[pos, 2*i+1] = odd

    def forward(self, seq_len: int, embedding: np.ndarray) -> np.ndarray:
        return embedding+self.pos_enc[:seq_len]

class PositionalEncodings:
    def __init__(self, T_max: int, d_emb: int):
        self.T_max = T_max
        self.d_emb = d_emb
        self.pos_enc = np.random.random(size=(self.T_max, self.d_emb))

    def forward(self, pos: list[int], embedding: np.ndarray) -> np.ndarray:
        return embedding+self.pos_enc[pos]

    def backward(self):
        pass # TODO: Write the backprop for learnt positional encodings