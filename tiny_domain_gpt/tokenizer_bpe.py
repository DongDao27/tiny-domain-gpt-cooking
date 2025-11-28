from pathlib import Path
from typing import List
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.normalizers import NFD, Lowercase, Sequence as NormSequence
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.trainers import BpeTrainer

class BPETokenizer:
    def __init__(self, tokenizer: Tokenizer):
        self.tokenizer = tokenizer
    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()
    def encode(self, s: str) -> List[int]:
        return self.tokenizer.encode(s).ids
    def decode(self, ids: List[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)
    def save(self, path: Path) -> None:
        path.write_text(self.tokenizer.to_str(), encoding='utf-8')
    @staticmethod
    def load(path: Path) -> 'BPETokenizer':
        tok = Tokenizer.from_file(str(path))
        return BPETokenizer(tok)
    @staticmethod
    def train_from_text(text: str, vocab_size: int = 8000, lowercase: bool = False) -> 'BPETokenizer':
        model = BPE(unk_token='[UNK]'); tok = Tokenizer(model)
        normalizers = [NFD()]; 
        if lowercase: normalizers.append(Lowercase())
        tok.normalizer = NormSequence(normalizers); tok.pre_tokenizer = Whitespace()
        trainer = BpeTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=['[PAD]', '[UNK]'])
        tok.train_from_iterator([text], trainer=trainer)
        return BPETokenizer(tok)
