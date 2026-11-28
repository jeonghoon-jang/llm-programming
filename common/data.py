"""Lab 4 공통 데이터: 코퍼스 → 어휘(vocab) → Dataset → DataLoader

교수님 Lab 4 코드(S5–S10)를 기준으로 정리.
  # [변경] 패키지 구조 때문에 형태를 바꾼 곳 (동작은 같음)
  # [추측] 슬라이드에 없어서 채워 넣은 곳
"""
import torch
from torch.utils.data import Dataset, DataLoader

# ---------------------------------------------------------------
# Sample Restaurant Corpus (Lab 4 S5–S6)
# ---------------------------------------------------------------
SAMPLE_SENTENCES = [
    "i want chinese food",
    "i want korean food",
    "i want italian food",
    "i want japanese food",
    "i want thai food",
    "i want indian food",
    "i want a chinese restaurant",
    "i want a korean restaurant",
    "i want an italian restaurant",
    "i want a japanese restaurant",
    "i want to eat chinese food",
    "i want to eat korean food",
    "i want to eat italian food",
    "i want to eat japanese food",
    "i would like chinese food",
    "i would like korean food",
    "i would like italian food",
    "i would like japanese food",
    "find a chinese restaurant",
    "find a korean restaurant",
    "find an italian restaurant",
    "find a japanese restaurant",
    "show me a chinese restaurant",
    "show me a korean restaurant",
    "show me an italian restaurant",
    "show me a japanese restaurant",
    "can you find a chinese restaurant",
    "can you find a korean restaurant",
    "can you find an italian restaurant",
    "can you find a japanese restaurant",
    "where can i eat chinese food",
    "where can i eat korean food",
    "where can i eat italian food",
    "where can i eat japanese food",
    "i want cheap chinese food",
    "i want cheap korean food",
    "i want expensive italian food",
    "find a cheap restaurant",
    "find a good restaurant",
    "find a nearby restaurant",
    "i want a restaurant downtown",
    "i want a restaurant nearby",
    "show me a restaurant downtown",
    "the chinese restaurant is good",
    "the korean restaurant is good",
    "the italian restaurant is expensive",
    "the thai restaurant is cheap",
]

# ---------------------------------------------------------------
# Special tokens (Lab 4 S7)
# ---------------------------------------------------------------
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]

# 특수 토큰은 항상 어휘 맨 앞 4칸이므로 ID가 고정된다.
PAD_ID = 0   # word_to_id["<pad>"]
BOS_ID = 1   # word_to_id["<bos>"]
EOS_ID = 2   # word_to_id["<eos>"]
UNK_ID = 3   # word_to_id["<unk>"]


# ---------------------------------------------------------------
# Build the Vocabulary (Lab 4 S7)
# ---------------------------------------------------------------
def build_vocab(sentences):
    words = []
    for sentence in sentences:
        words.extend(sentence.lower().split())

    vocab = SPECIAL_TOKENS + sorted(set(words))
    word_to_id = {word: i for i, word in enumerate(vocab)}
    id_to_word = {i: word for word, i in word_to_id.items()}
    return vocab, word_to_id, id_to_word


# ---------------------------------------------------------------
# Prepare Next-word Training Data (Lab 4 S9–S10)
#   Input : <bos> i want chinese food
#   Target: i want chinese food <eos>
# ---------------------------------------------------------------
class LanguageModelDataset(Dataset):
    # [변경] 원본은 전역 word_to_id, MAX_LEN을 직접 사용.
    #        코퍼스를 바꿀 수 있도록(BeRP) 인자로 받는다.
    def __init__(self, sentences, word_to_id, max_len):
        self.examples = []
        for sentence in sentences:
            tokens = sentence.lower().split()

            ids = [BOS_ID]
            for word in tokens:
                ids.append(word_to_id.get(word, UNK_ID))
            ids.append(EOS_ID)

            x = ids[:-1]          # 입력: 마지막 토큰 제외
            y = ids[1:]           # 정답: 한 칸 뒤로 밀림 (next word)

            x = x[:max_len]
            y = y[:max_len]

            padding = max_len - len(x)
            x = x + [PAD_ID] * padding
            y = y + [PAD_ID] * padding

            self.examples.append((
                torch.tensor(x, dtype=torch.long),   # [max_len]
                torch.tensor(y, dtype=torch.long),   # [max_len]
            ))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        return self.examples[index]


# ---------------------------------------------------------------
# 현재 사용 중인 코퍼스 상태 (cm.vocab_size, cm.loader 등으로 접근)
# ---------------------------------------------------------------
sentences = None
vocab = None
word_to_id = None
id_to_word = None
vocab_size = None
MAX_LEN = None
dataset = None
loader = None


def use_corpus(new_sentences, max_len=12, batch_size=16, shuffle=True):
    """[추측] 코퍼스를 바꾸고 어휘·Dataset·DataLoader를 다시 만든다.

    원본 노트북에서는 셀을 다시 실행하면 되던 작업을 함수 하나로 묶은 것.
    Lab 5 BeRP 실습(S23): use_corpus(berp_sentences, max_len=20, batch_size=64)
    """
    global sentences, vocab, word_to_id, id_to_word, vocab_size
    global MAX_LEN, dataset, loader

    sentences = new_sentences
    vocab, word_to_id, id_to_word = build_vocab(sentences)
    vocab_size = len(vocab)
    MAX_LEN = max_len

    dataset = LanguageModelDataset(sentences, word_to_id, MAX_LEN)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    print(f"Vocabulary size: {vocab_size} | sentences: {len(sentences)} "
          f"| MAX_LEN: {MAX_LEN} | batches: {len(loader)}")


# import 될 때 Lab 4 기본 코퍼스로 초기화 (MAX_LEN=12, batch_size=16)
use_corpus(SAMPLE_SENTENCES)
