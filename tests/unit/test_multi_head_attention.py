import torch
from torch import nn
from torch.testing import assert_close

from brain_computer_interface.transformer.multi_head_attention import MultiHeadAttention


def test_multi_head_attention():
    num_hiddens, num_heads = 100, 5
    attention = MultiHeadAttention(
        num_hiddens, num_hiddens, num_hiddens, num_hiddens, num_heads, 0.5
    )
    attention.eval()
    batch_size, num_queries = 2, 4
    num_kvpairs, valid_lens = 6, torch.tensor([3, 2])
    X = torch.ones((batch_size, num_queries, num_hiddens))
    Y = torch.ones((batch_size, num_kvpairs, num_hiddens))
    assert_close(attention(X, Y, Y, valid_lens).shape, torch.Size([2, 4, 100]))
