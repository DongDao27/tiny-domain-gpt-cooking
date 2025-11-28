import json
from pathlib import Path
from typing import List
class ByteTokenizer:
    def __init__(self): self.vocab_size=256
    def encode(self,s:str)->List[int]: return list(s.encode('utf-8','ignore'))
    def decode(self,ids:List[int])->str: return bytes(ids).decode('utf-8','ignore')
    def save(self,p:Path): p.write_text(json.dumps({'type':'byte','vocab_size':256}),encoding='utf-8')
