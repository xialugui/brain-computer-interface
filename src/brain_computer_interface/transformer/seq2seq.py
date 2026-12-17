"""Transformer 编码器-解码器（Seq2Seq）的训练与贪心预测。

``d2l`` 中 ``train_seq2seq`` / ``predict_seq2seq`` 的纯 PyTorch 版本，配合
:class:`TransformerEncoder` 与 :class:`TransformerDecoder` 使用。数据约定与课程一致：

* 源序列 ``X``：形状 ``(batch_size, num_steps)``，不足补 ``<pad>``；
* 源有效长度 ``X_valid_len``：每条样本去掉 ``<pad>`` 后的长度，用于编码器自注意力掩码；
* 目标序列 ``Y``：词元列表末尾接 ``<eos>``，再截断或补 ``<pad>`` 到 ``num_steps``；
* 目标有效长度 ``Y_valid_len``：``Y`` 中非 ``<pad>`` 的个数，用于忽略损失里的填充位。

编码器与解码器一起训练，共用一个优化器。训练阶段解码器采用教师强制
（teacher forcing）：解码器输入相对目标右移一位，首位补 ``<bos>``；解码器块自身
会按位置构造下三角掩码，防止看到未来的词元；编码器输出的 ``enc_outputs`` 连同
``enc_valid_lens`` 通过 ``decoder.init_state`` 传给解码器做编码器-解码器注意力。
"""

import torch
from torch import nn

from brain_computer_interface.transformer.attention_scoring_function import (
    sequence_mask,
)
from brain_computer_interface.transformer.transformer import (
    TransformerDecoder,
    TransformerEncoder,
)


class Seq2SeqLoss(nn.Module):
    """忽略 ``<pad>`` 位置的交叉熵损失。"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def forward(
        self, pred: torch.Tensor, label: torch.Tensor, valid_len: torch.Tensor
    ) -> torch.Tensor:
        # pred: (batch_size, num_steps, vocab_size)，label: (batch_size, num_steps)
        mask = sequence_mask(
            torch.ones_like(label, dtype=torch.float32), valid_len, value=0
        )
        loss = nn.functional.cross_entropy(
            pred.reshape(-1, pred.shape[-1]), label.reshape(-1), reduction="none"
        )
        mask = mask.reshape(-1)
        return (loss * mask).sum() / mask.sum()


def xavier_init_weights(module: nn.Module) -> None:
    """线性层用 Xavier 初始化，词嵌入用小方差正态分布。

    Transformer 默认的线性层初始化配合按 ``sqrt(num_hiddens)`` 放缩的嵌入，
    小模型上收敛较慢；按 d2l 的做法在训练前显式初始化。
    """
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=0.01)


def train_seq2seq(
    encoder: TransformerEncoder,
    decoder: TransformerDecoder,
    data_iter,
    lr: float,
    num_epochs: int,
    bos: int,
    device: torch.device,
    grad_clip: float = 1.0,
    init_weights: bool = True,
) -> list[float]:
    """联合训练编码器与解码器，返回每一轮的平均损失。

    ``data_iter`` 每次产出一个批次 ``(X, X_valid_len, Y, Y_valid_len)``，
    含义见模块文档。``init_weights`` 为真时先用 :func:`xavier_init_weights`
    重置两个模型的参数（与 d2l 一致）。
    """
    if init_weights:
        encoder.apply(xavier_init_weights)
        decoder.apply(xavier_init_weights)
    encoder.to(device)
    decoder.to(device)
    params = list(encoder.parameters()) + list(decoder.parameters())
    optimizer = torch.optim.Adam(params, lr=lr)
    loss_fn = Seq2SeqLoss()
    epoch_losses: list[float] = []

    for _epoch in range(num_epochs):
        encoder.train()
        decoder.train()
        total_loss, num_batches = 0.0, 0
        for X, X_valid_len, Y, Y_valid_len in data_iter:
            X, X_valid_len = X.to(device), X_valid_len.to(device)
            Y, Y_valid_len = Y.to(device), Y_valid_len.to(device)
            # 教师强制：解码器输入是目标右移一位后、首位换成的 <bos>
            bos_tokens = torch.full(
                (Y.shape[0], 1), bos, dtype=torch.long, device=device
            )
            dec_input = torch.cat((bos_tokens, Y[:, :-1]), dim=1)

            optimizer.zero_grad(set_to_none=True)
            enc_outputs = encoder(X, X_valid_len)
            state = decoder.init_state(enc_outputs, X_valid_len)
            Y_hat, _ = decoder(dec_input, state)
            loss = loss_fn(Y_hat, Y, Y_valid_len)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(params, grad_clip)
            optimizer.step()

            total_loss += float(loss.detach())
            num_batches += 1
        epoch_losses.append(total_loss / max(num_batches, 1))
    return epoch_losses


@torch.no_grad()
def predict_seq2seq(
    encoder: TransformerEncoder,
    decoder: TransformerDecoder,
    X: torch.Tensor,
    X_valid_len: torch.Tensor,
    bos: int,
    eos: int,
    pad: int,
    num_steps: int,
) -> torch.Tensor:
    """贪心解码：从 ``<bos>`` 起逐词元生成，遇到 ``<eos>`` 停止。

    返回形状 ``(batch_size, generated_steps)`` 的词元索引，不含开头的 ``<bos>``；
    已完成序列的后续位置填 ``<pad>``。
    """
    encoder.eval()
    decoder.eval()
    device = next(encoder.parameters()).device
    X, X_valid_len = X.to(device), X_valid_len.to(device)

    enc_outputs = encoder(X, X_valid_len)
    state = decoder.init_state(enc_outputs, X_valid_len)
    dec_input = torch.full((X.shape[0], 1), bos, dtype=torch.long, device=device)
    outputs: list[torch.Tensor] = []
    finished = torch.zeros(X.shape[0], dtype=torch.bool, device=device)

    for _ in range(num_steps):
        Y, state = decoder(dec_input, state)
        next_token = Y.argmax(dim=-1)  # (batch_size, 1)
        # 已结束的序列之后只喂 <pad>，输出也记为 <pad>
        next_token = next_token.masked_fill(finished[:, None], pad)
        outputs.append(next_token)
        finished |= next_token.squeeze(1) == eos
        dec_input = next_token
        if bool(finished.all()):
            break
    return torch.cat(outputs, dim=1)
