import numpy as np

from core.Embeddings import Embeddings
from core.PositionalEncodings import SinusoidalPositionalEncodings
from core.LayerNorm import LayerNorm
from core.Attention import BidirectionalAttention
from core.FFN import FFN

from utils.word2idx import word2idx, seq2idx

class Transformer:
    def __init__(self, B: int, T_max: int, d_emb: int, d_model: int, embedding: Embeddings, positional_encoder: SinusoidalPositionalEncodings, layer_norm: LayerNorm, attention: BidirectionalAttention, ffn: FFN):
        self.embeddings = embedding
        self.positional_encoding = positional_encoder
        self.ln = layer_norm
        self.attn = attention
        self.ffn = ffn

        self.batch = B
        self.seq_len = T_max
        self.d_emb = d_emb
        self.d_model = d_model
        
        self.X = np.zeros(shape=(self.batch, self.seq_len, self.d_emb))
        self.pos_indices = np.array([[pos for pos in range(self.d_emb)] for _ in range(self.seq_len)])

    def encoder_block():
        pass

    def forward(self, input: list[list[str]]):
        valid_batch_indices = range(len(input))
        valid_seq_lens = [len(i) for i in input]

        # Embedding
        for idx, seq in enumerate(input):
            self.X[idx][range(valid_seq_lens[idx])] = self.embeddings.forward(seq_word_vocab_indices=seq2idx(seq=seq))
        
        # Pos encodings
        for idx in valid_batch_indices:
            self.X[idx] += self.positional_encoding.forward(seq_len=valid_seq_lens[idx])

        