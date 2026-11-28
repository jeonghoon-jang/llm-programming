"""모델 학습 (Lab 4 S11–S12)

  # [변경] 패키지 구조 때문에 형태를 바꾼 곳 (동작은 같음)
  # [추측] 슬라이드에 없어서 채워 넣은 곳
"""
import torch
import torch.nn as nn

from . import data            # data.PAD_ID, data.vocab_size 를 "호출 시점"에 읽는다
from .device import device


def train_model(model, loader, epochs=200, learning_rate=0.003):
    model = model.to(device)

    # PAD 자리는 정답이 아니므로 loss 계산에서 제외
    criterion = nn.CrossEntropyLoss(ignore_index=data.PAD_ID)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    model.train()

    losses = []                                   # [추측] epoch별 평균 loss 기록
    for epoch in range(epochs):
        total_loss = 0

        for x, y in loader:
            x = x.to(device)                      # [B, L]
            y = y.to(device)                      # [B, L]

            optimizer.zero_grad()                 # 1) 이전 기울기 지우기
            logits = model(x)                     # 2) 순전파 → [B, L, V]
            loss = criterion(                     # 3) 오차 계산
                logits.reshape(-1, data.vocab_size),   # [B*L, V]
                y.reshape(-1),                         # [B*L]
            )
            loss.backward()                       # 4) 역전파
            optimizer.step()                      # 5) 가중치 갱신

            total_loss += loss.item()             # 텐서 → 파이썬 숫자

        # [변경] 원본은 20 epoch마다 출력할 때만 평균을 계산. 그래프용으로 매 epoch 계산
        average_loss = total_loss / len(loader)
        losses.append(average_loss)               # [추측]

        if (epoch + 1) % 20 == 0:
            print(f"Epoch: {epoch+1:3d}, Loss: {average_loss:.4f}")

    return losses                                 # [추측] Lab 5 S20 loss 그래프용
