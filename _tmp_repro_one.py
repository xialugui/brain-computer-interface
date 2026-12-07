"""Single-subject check: preprocess according to the paper and train EEGBaseNet."""

import importlib.util

import mne
import numpy as np
import torch
from braindecode.datasets import MOABBDataset
from sklearn.model_selection import StratifiedKFold
from torch import nn

MODEL_PATH = r"src/brain_computer_interface/eeg-fnirs/eegbasenet.py"
spec = importlib.util.spec_from_file_location("eegbasenet", MODEL_PATH)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
EEGBaseNet = mod.EEGBaseNet

NON_EEG = {"VEOG", "HEOG", "Stim"}


def pre_stimulus_baseline(raw, baseline_sec=3.0):
    sfreq = float(raw.info["sfreq"])
    data = raw.get_data()
    n_times = data.shape[1]
    onsets = np.unique(
        np.round(np.asarray(raw.annotations.onset) * sfreq).astype(int)
    )
    onsets = onsets[(onsets > 0) & (onsets < n_times)]
    n_base = max(int(round(baseline_sec * sfreq)), 1)
    idx = np.arange(n_times)
    seg = np.clip(np.searchsorted(onsets, idx, side="right") - 1, 0, onsets.size - 1)
    means = np.stack(
        [data[:, max(o - n_base, 0) : o].mean(axis=1) for o in onsets]
    )
    raw._data = data - means[seg].T
    return raw


def load_subject(subject):
    ds = MOABBDataset(
        dataset_name="Shin2017A",
        subject_ids=[subject],
        dataset_kwargs={"accept": True},
    )
    X, y = [], []
    for rec in ds.datasets:
        raw = rec.raw.copy()
        raw.drop_channels([ch for ch in NON_EEG if ch in raw.ch_names])
        raw.filter(l_freq=0.5, h_freq=50.0, verbose="ERROR")
        raw._data = raw.get_data() * 1e6  # V -> uV
        pre_stimulus_baseline(raw, baseline_sec=3.0)
        events, event_id = mne.events_from_annotations(raw, verbose="ERROR")
        epochs = mne.Epochs(
            raw,
            events,
            event_id=event_id,
            tmin=0.0,
            tmax=10.0 - 1.0 / raw.info["sfreq"],  # 2000 samples, endpoint excluded
            baseline=None,
            preload=True,
            verbose="ERROR",
        )
        X.append(epochs.get_data())
        y.append(
            np.array(
                [1 if epochs.events[i, 2] == event_id["right_hand"] else 0
                 for i in range(len(epochs))]
            )
        )
    return np.concatenate(X), np.concatenate(y)


def run_fold(X_tr, y_tr, X_te, y_te, seed=0, n_epochs=300, lr=1e-3, batch_size=16):
    torch.manual_seed(seed)
    model = EEGBaseNet(f1=16, d=4, n_classes=2, in_channels=X_tr.shape[1],
                      input_window_samples=X_tr.shape[2])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    Xt = torch.as_tensor(X_tr, dtype=torch.float32)
    yt = torch.as_tensor(y_tr, dtype=torch.long)
    model.train()
    for _ in range(n_epochs):
        perm = torch.randperm(len(Xt))
        for start in range(0, len(Xt), batch_size):
            b = perm[start : start + batch_size]
            if len(b) < 2:  # BatchNorm needs more than one sample
                continue
            opt.zero_grad()
            loss = loss_fn(model(Xt[b]), yt[b])
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(torch.as_tensor(X_te, dtype=torch.float32)).argmax(1).numpy()
    return float((pred == y_te).mean())


subject = 1
X, y = load_subject(subject)
print("X:", X.shape, "| y:", np.bincount(y), "| uV range:", round(float(X.std()), 2))

accs = []
for fold, (tr, te) in enumerate(
    StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y)
):
    acc = run_fold(X[tr], y[tr], X[te], y[te], seed=fold)
    accs.append(acc)
    print(f"fold {fold}: {acc * 100:.2f}%")
print(f"subject {subject} 5-fold accuracy: {np.mean(accs) * 100:.2f} +- {np.std(accs) * 100:.2f}%")
