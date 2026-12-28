import numpy as np

class Embeddings:
    def __init__(self, vocab_size: int, d_emb: int):
        self.V = vocab_size
        self.d_emb = d_emb
        self.word_embeddings = np.random.random(size=(self.V, self.d_emb))

    def forward(self, seq_word_vocab_indices: list[int]) -> np.ndarray:
        return self.word_embeddings[seq_word_vocab_indices]

    def backward(self):
        pass # TODO: Implement the backprop of word_embeddings layer

if __name__ == "__main__":
    test = [10, 20, 30]
    E = Embeddings(vocab_size=500, d_emb=512)
    ans = E.forward(test)
    print(ans.shape)