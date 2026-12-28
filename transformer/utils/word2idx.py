import json
from pathlib import Path

VOCAB_PATH = Path("vocabulary.json")

with open(VOCAB_PATH, "r") as _file:
    vocab = json.load(_file)

def word2idx(word: str) -> int:
    return vocab.get(word, 10**9+7)

def seq2idx(seq: list[str]) -> list[int]:
    out = []
    for word in seq:
        out.append(word2idx(word))
    return out

if __name__=="__main__":
    print(word2idx("hello"))