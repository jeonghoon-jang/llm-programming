"""Vanilla RNN 언어모델 (Lab 4 S19–S20)"""
import torch.nn as nn

from common.data import PAD_ID


class RNNLanguageModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim=64, hidden_dim=128):
        super().__init__()

        # 단어 ID → 벡터 (Word2Vec의 임베딩 행렬과 같은 역할)
        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=PAD_ID,
        )

        # 시점마다 h_t = tanh(W_xh x_t + W_hh h_(t-1) + b) 를 계산
        self.rnn = nn.RNN(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )

        # 은닉 상태 → 어휘 점수(logits)
        self.output = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x):
        # x: [batch, seq]
        embedded = self.embedding(x)
        # embedded: [batch, seq, embedding_dim]
        hidden_states, hidden = self.rnn(embedded)
        # hidden_states: [batch, seq, hidden_dim]   모든 시점의 h_t
        # hidden:        [1, batch, hidden_dim]     마지막 시점의 h_T
        logits = self.output(hidden_states)
        # logits: [batch, seq, vocab_size]
        return logits
