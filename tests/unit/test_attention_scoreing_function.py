import torch
from torch import nn
from brain_computer_interface.transformer.attention_scoring_function import (
    AdditiveAttention,
)

from torch.testing import assert_close


def test_additive_attention():
    queries, keys = torch.normal(0, 1, (2, 1, 20)), torch.ones((2, 10, 2))
    # values的小批量，两个值矩阵是相同的
    values = torch.arange(40, dtype=torch.float32).reshape(1, 10, 4).repeat(2, 1, 1)
    valid_lens = torch.tensor([2, 6])

    attention = AdditiveAttention(
        key_size=2, query_size=20, num_hiddens=8, dropout=nn.Dropout(0.1)
    )
    attention.eval()
    assert_close(
        attention(queries, keys, values, valid_lens),
        torch.tensor(
            [[[2.0000, 3.0000, 4.0000, 5.0000]], [[10.0000, 11.0000, 12.0000, 13.000]]]
        ),
    )
