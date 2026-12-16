from torch.nn import Dropout
import torch
from torch import nn

from brain_computer_interface.transformer.attention_scoring_function import (
    DotProductAttention,
)


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        key_size,
        query_size,
        value_size,
        num_hiddens,
        num_heads,
        dropout,
        bias=False,
        **kwarg,
    ):
        super().__init__(**kwarg)
        self.num_heads = num_heads
        self.attention = DotProductAttention(Dropout(dropout))
        self.W_q = nn.Linear(query_size, num_hiddens, bias=bias)
        self.W_k = nn.Linear(key_size, num_hiddens, bias=bias)
        self.W_v = nn.Linear(value_size, num_hiddens, bias=bias)
        self.W_o = nn.Linear(num_hiddens, num_hiddens, bias=bias)
