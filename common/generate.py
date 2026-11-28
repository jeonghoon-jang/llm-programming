"""텍스트 생성: temperature + top-k sampling (Lab 4 S13–S16)

  # [수정] 슬라이드의 명백한 오타를 고친 곳
"""
import torch
import torch.nn.functional as F

from . import data
from .device import device


def generate_text(
    model,
    prompt="i want",
    max_new_tokens=12,
    temperature=0.8,
    top_k=3,
):
    model.eval()                                  # 평가 모드

    prompt_words = prompt.lower().split() if prompt else []

    ids = [data.BOS_ID]
    for word in prompt_words:
        ids.append(data.word_to_id.get(word, data.UNK_ID))

    with torch.no_grad():                         # 기울기 계산 끄기
        for _ in range(max_new_tokens):
            context = ids[-data.MAX_LEN:]         # 최근 MAX_LEN개만 사용

            x = torch.tensor(
                [context],                        # [수정] 원본 context → [context]
                dtype=torch.long,
                device=device,
            )                                     # [1, L]

            logits = model(x)                     # [1, L, V]
            next_logits = logits[0, -1]           # [V]  마지막 위치 = 다음 단어 점수
            next_logits = next_logits / temperature

            if top_k is not None:                 # Top-k sampling
                values, indices = torch.topk(next_logits, top_k)        # [k], [k]
                probabilities = F.softmax(values, dim=-1)               # [k]
                sampled_index = torch.multinomial(probabilities, 1)     # [1]
                next_id = indices[sampled_index].item()
            else:                                 # 전체 어휘에서 sampling
                probabilities = F.softmax(next_logits, dim=-1)          # [V]
                next_id = torch.multinomial(probabilities, 1).item()

            if next_id == data.EOS_ID:            # <eos>가 나오면 종료
                break
            ids.append(next_id)

    generated_words = []
    for token_id in ids:
        word = data.id_to_word[token_id]
        if word not in data.SPECIAL_TOKENS:       # 특수 토큰 제거
            generated_words.append(word)

    return " ".join(generated_words)              # [수정] 원본 "" → " "
