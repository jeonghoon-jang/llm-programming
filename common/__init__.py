"""common: Lab 4~5 공통 모듈.   import common as cm  →  cm.device, cm.loader ...

교수님 노트북의 common.py 역할을 파일 4개로 나눈 것. 사용법(cm.이름)은 같다.
  device.py   GPU 설정        (Lab 4 S4)
  data.py     코퍼스·어휘·Dataset·DataLoader (Lab 4 S5–S10)
  train.py    train_model     (Lab 4 S11–S12)
  generate.py generate_text   (Lab 4 S13–S16)

  # [변경] 패키지 구조 때문에 형태를 바꾼 곳 (동작은 같음)
"""
from .device import device, set_seed
from . import data
from .data import (
    SPECIAL_TOKENS, PAD_ID, BOS_ID, EOS_ID, UNK_ID,   # 항상 같은 값 → 이름을 바로 가져와도 안전
    build_vocab, LanguageModelDataset, use_corpus,
)
from .train import train_model
from .generate import generate_text

# 코퍼스를 바꾸면(use_corpus) 달라지는 값들.
# 여기서 이름을 복사해 두면 옛날 값이 남으므로, 쓸 때마다 data 모듈에서 읽어 온다.
_CORPUS_STATE = {
    "sentences", "vocab", "word_to_id", "id_to_word",
    "vocab_size", "MAX_LEN", "dataset", "loader",
}


def __getattr__(name):                            # [변경] cm.vocab_size → data.vocab_size
    if name in _CORPUS_STATE:
        return getattr(data, name)
    raise AttributeError(f"module 'common' has no attribute {name!r}")
