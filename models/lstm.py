"""LSTM 언어모델 (Lab 4 S26–S27) — RNN과 다른 곳은 nn.RNN → nn.LSTM 뿐"""
import torch.nn as nn

from common.data import PAD_ID


class LSTMLanguageModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim=64, hidden_dim=128):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=PAD_ID,
        )

        # 게이트 4개(i, f, g, o)와 셀 상태 c_t를 가진 순환층
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )

        self.output = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        # x: [batch, seq]
        embedded = self.embedding(x)
        # embedded: [batch, seq, embedding_dim]
        hidden_states, (h, c) = self.lstm(embedded)
        # hidden_states: [batch, seq, hidden_dim]
        # h, c:          [1, batch, hidden_dim]  마지막 시점의 은닉 상태와 셀 상태
        logits = self.output(hidden_states)
        # logits: [batch, seq, vocab_size]
        return logits
