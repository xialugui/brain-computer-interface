import itertools

import torch
from torch.testing import assert_close

from brain_computer_interface.rnn.utils import Vocab
from brain_computer_interface.transformer.seq2seq import predict_seq2seq, train_seq2seq
from brain_computer_interface.transformer.transformer import (
    TransformerEncoder,
    TransformerDecoder,
)


def test_transformer_encoder():
    encoder = TransformerEncoder(200, 24, 24, 24, 24, [100, 24], 24, 48, 8, 2, 0.5)
    valid_lens = torch.tensor([3, 2])
    encoder.eval()

    assert_close(
        encoder(torch.ones((2, 100), dtype=torch.long), valid_lens).shape,
        torch.Size([2, 100, 24]),
    )


def _build_vocab():
    """词表：0 为 <unk>，随后是 <pad>、<bos>、<eos>，再是 3 个符号。"""
    symbols = list("abc")
    return Vocab([[s] for s in symbols], reserved_tokens=["<pad>", "<bos>", "<eos>"])


def _build_pairs():
    """构造“序列反转”平行语料：目标序列是源序列的倒序。"""
    symbols = list("abc")
    return [
        (list(source), list(reversed(source)))
        for length in (2, 3)
        for source in itertools.product(symbols, repeat=length)
    ]


def _truncate_pad(line, num_steps, padding_token):
    if len(line) > num_steps:
        return line[:num_steps]
    return line + [padding_token] * (num_steps - len(line))


class _ParallelCorpus:
    """把平行语料转成张量，迭代时产出 ``(X, X_valid_len, Y, Y_valid_len)``。

    ``Y`` 在目标词元末尾接 ``<eos>``，再截断或补 ``<pad>``；``*_valid_len`` 是
    去掉 ``<pad>`` 后的真实长度，分别用于编码器注意力掩码和损失掩码。
    """

    def __init__(self, pairs, vocab, num_steps):
        pad, eos = vocab["<pad>"], vocab["<eos>"]
        self.src = torch.tensor(
            [_truncate_pad(vocab[source], num_steps, pad) for source, _ in pairs]
        )
        self.tgt = torch.tensor(
            [
                _truncate_pad(vocab[target] + [eos], num_steps, pad)
                for _, target in pairs
            ]
        )
        self.src_valid_len = (self.src != pad).sum(dim=1)
        self.tgt_valid_len = (self.tgt != pad).sum(dim=1)
        self.sizes = list(range(0, len(pairs), len(pairs)))  # 整批训练，结果可复现

    def __iter__(self):
        for start in self.sizes:
            yield (
                self.src[start:],
                self.src_valid_len[start:],
                self.tgt[start:],
                self.tgt_valid_len[start:],
            )


def test_transformer():
    torch.manual_seed(0)
    num_hiddens, num_layers, dropout = 16, 2, 0.0
    num_steps = 4
    lr, num_epochs = 0.01, 120
    ffn_num_input, ffn_num_hiddens, num_heads = 16, 32, 4
    key_size, query_size, value_size = 16, 16, 16
    norm_shape = [16]
    device = torch.device("cpu")

    vocab = _build_vocab()
    pairs = _build_pairs()
    corpus = _ParallelCorpus(pairs, vocab, num_steps)

    encoder = TransformerEncoder(
        len(vocab),
        key_size,
        query_size,
        value_size,
        num_hiddens,
        norm_shape,
        ffn_num_input,
        ffn_num_hiddens,
        num_heads,
        num_layers,
        dropout,
    )
    decoder = TransformerDecoder(
        len(vocab),
        key_size,
        query_size,
        value_size,
        num_hiddens,
        norm_shape,
        ffn_num_input,
        ffn_num_hiddens,
        num_heads,
        num_layers,
        dropout,
    )

    losses = train_seq2seq(
        encoder,
        decoder,
        corpus,
        lr=lr,
        num_epochs=num_epochs,
        bos=vocab["<bos>"],
        device=device,
    )
    assert losses[-1] < losses[0] * 0.1

    # 贪心解码，验证“把源序列倒序输出”
    predicted = predict_seq2seq(
        encoder,
        decoder,
        corpus.src,
        corpus.src_valid_len,
        bos=vocab["<bos>"],
        eos=vocab["<eos>"],
        pad=vocab["<pad>"],
        num_steps=num_steps,
    )
    matched = sum(
        torch.equal(predicted[i, :valid_len], corpus.tgt[i, :valid_len])
        for i, valid_len in enumerate(corpus.tgt_valid_len.tolist())
    )
    assert matched == len(pairs)

