import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import numpy as np
    import torch
    from braindecode.datasets import MOABBDataset
    from numpy import multiply

    from braindecode.preprocessing import (
        Preprocessor,
        exponential_moving_standardize,
        preprocess,
    )

    return (
        MOABBDataset,
        Preprocessor,
        exponential_moving_standardize,
        multiply,
        np,
        preprocess,
        torch,
    )


@app.cell
def _(MOABBDataset):
    dataset = MOABBDataset(
        dataset_name="Shin2017A",
        subject_ids=[1],
        # dataset_load_kwargs={"accept": True},
        dataset_kwargs={"accept": True},
    )
    return (dataset,)


@app.cell
def _(np):
    import mne
    from loguru import logger

    def stim_events_to_annotations(raw, description="stimulus"):
        """Store stimulus onsets as annotations so they survive channel picking.

        Baseline correction is computed after filtering, but ``pick_types``
        removes the stim channel before that step, hence the events are copied
        into ``raw.annotations`` (unaffected by channel picking) beforehand.

        Parameters
        ----------
        raw : mne.io.BaseRaw
            Continuous data, possibly containing a stim channel.
        description : str
            Annotation description used to tag the stimulus onsets.

        Returns
        -------
        mne.io.BaseRaw
            The same raw object, with stimulus annotations appended.
        """
        try:
            events = mne.find_events(raw, verbose="ERROR")
        except Exception:  # no stim channel in this recording
            events = np.empty((0, 3), dtype=int)
        if events.size == 0:
            logger.warning("No stimulus events found; baseline correction will be skipped.")
            return raw

        onsets = (events[:, 0] - int(raw.first_samp)) / float(raw.info["sfreq"])
        raw.annotations.append(onsets, np.zeros(onsets.size), description)
        return raw

    def pre_stimulus_baseline_correction(
        raw,
        baseline_sec=3.0,
        description="stimulus",
        interpolate=True,
    ):
        """Remove the mean of the ``baseline_sec`` seconds preceding each stimulus.

        For every stimulus onset the mean of the preceding baseline window is
        subtracted from the signal. With ``interpolate=True`` the per-trial
        values are linearly interpolated into a continuous baseline curve, so
        the corrected signal stays continuous (data before the first stimulus
        is shifted by the first value, data after the last one by the last
        value). With ``interpolate=False`` every trial is shifted by its own
        constant, i.e. the exact per-trial baseline correction used for epochs.

        Parameters
        ----------
        raw : mne.io.BaseRaw
            Filtered continuous data carrying the stimulus annotations created
            by ``stim_events_to_annotations``.
        baseline_sec : float
            Length of the pre-stimulus baseline window in seconds.
        description : str
            Annotation description that marks the stimulus onsets.
        interpolate : bool
            Whether to interpolate the per-trial baselines into a continuous
            curve instead of applying a constant shift per trial.

        Returns
        -------
        mne.io.BaseRaw
            The same raw object with baseline-corrected data.
        """
        sfreq = float(raw.info["sfreq"])
        stim_mask = np.asarray(raw.annotations.description) == description
        if not stim_mask.any():
            logger.warning(
                "No '{}' annotations found; skipping baseline correction.", description
            )
            return raw

        data = raw.get_data()
        n_times = data.shape[1]
        onsets = np.round(np.asarray(raw.annotations.onset)[stim_mask] * sfreq).astype(int)
        onsets = np.unique(onsets[(onsets > 0) & (onsets < n_times)])
        if onsets.size == 0:
            return raw

        n_baseline = max(int(round(baseline_sec * sfreq)), 1)
        used, means = [], []
        for onset in onsets:
            start = max(onset - n_baseline, 0)
            used.append(onset)
            means.append(data[:, start:onset].mean(axis=1))
        used = np.asarray(used)
        means = np.asarray(means)  # (n_stimuli, n_channels)

        index = np.arange(n_times)
        if interpolate:
            baseline = np.vstack(
                [np.interp(index, used, means[:, ch]) for ch in range(data.shape[0])]
            )
        else:
            segment = np.clip(
                np.searchsorted(used, index, side="right") - 1, 0, used.size - 1
            )
            baseline = means[segment].T

        raw._data = data - baseline
        return raw

    return


@app.cell
def _(
    Preprocessor,
    dataset,
    exponential_moving_standardize,
    multiply,
    preprocess,
):
    low_cut_hz = 0.5  # low cut frequency for filtering
    high_cut_hz = 40  # high cut frequency for filtering
    # Parameters for exponential moving standardization
    factor_new = 1e-3
    init_block_size = 1000
    # Factor to convert from V to uV
    factor = 1e6
    # Length (in seconds) of the pre-stimulus window averaged into the baseline
    baseline_sec = 3

    preprocessors = [
        # Keep stimulus onsets as annotations before the stim channel is dropped
        # Preprocessor(stim_events_to_annotations, apply_on_array=False),
        Preprocessor("pick_types", eeg=True, meg=False, stim=False),  # Keep EEG sensors
        Preprocessor(lambda data: multiply(data, factor)),  # Convert from V to uV
        Preprocessor("filter", l_freq=low_cut_hz, h_freq=high_cut_hz),  # Bandpass filter
        # Preprocessor(
        #     pre_stimulus_baseline_correction,  # Pre-stimulus mean baseline
        #     apply_on_array=False,
        #     baseline_sec=baseline_sec,
        # ),
        Preprocessor(
            exponential_moving_standardize,  # Exponential moving standardization
            factor_new=factor_new,
            init_block_size=init_block_size,
        ),
    ]

    # Transform the data
    preprocess(dataset, preprocessors, n_jobs=-1)
    return


@app.cell
def _(dataset):
    from braindecode.preprocessing import create_windows_from_events

    trial_start_offset_seconds = 0
    # Paper protocol: 10 s trial window -> 30 x 2000 samples at 200 Hz
    window_seconds = 10
    # Extract sampling frequency, check that they are same in all datasets
    sfreq = dataset.datasets[0].raw.info["sfreq"]
    # assert all([ds.raw.info["sfreq"] == sfreq for ds in dataset.datasets])
    # Calculate the trial start offset in samples.
    trial_start_offset_samples = int(trial_start_offset_seconds * sfreq)
    window_size_samples = int(window_seconds * sfreq)
    # Only the motor-imagery annotations become targets. The mapping is passed
    # explicitly so that extra annotations (e.g. the zero-duration "stimulus"
    # markers appended by stim_events_to_annotations) never become a class.
    mapping = {"left_hand": 0, "right_hand": 1}
    # Create windows using braindecode function for this. It needs parameters to define how
    # trials should be used. The window size and stride are given explicitly:
    # when both are None, braindecode infers them from the duration of the first
    # trial, and a zero-duration annotation makes the inferred stride 0, which
    # raises "arange: cannot compute length" inside np.arange(start, stop, stride).
    windows_dataset = create_windows_from_events(
        dataset,
        trial_start_offset_samples=trial_start_offset_samples,
        trial_stop_offset_samples=0,
        window_size_samples=window_size_samples,
        window_stride_samples=window_size_samples,
        mapping=mapping,
        preload=True,
    )
    print(f"{len(windows_dataset)} windows of shape {windows_dataset[0][0].shape}")
    return (windows_dataset,)


@app.cell
def _(torch, windows_dataset):
    from brain_computer_interface.eeg_fnirs.eegbasenet import EEGBaseNet
    from braindecode.util import set_random_seeds

    cuda = torch.cuda.is_available()  # check if GPU is available, if True chooses to use it
    device = "cuda" if cuda else "cpu"
    if cuda:
        torch.backends.cudnn.benchmark = True
    seed = 42
    set_random_seeds(seed=seed, cuda=cuda)

    n_classes = 2
    classes = list(range(n_classes))
    # Extract number of chans and time steps from dataset
    n_chans = windows_dataset[0][0].shape[0]
    n_times = windows_dataset[0][0].shape[1]

    # The ShallowFBCSPNet is a `nn.Sequential` model

    model = EEGBaseNet(
        f1=16,
        d=4,
        n_classes=n_classes,
        in_channels=n_chans,
        input_window_samples=n_times,
    )

    # Display torchinfo table describing the model
    print(model)

    # Send model to GPU
    if cuda:
        model.cuda()
    return EEGBaseNet, device, n_chans, n_times


@app.cell
def _(np, windows_dataset):
    # 把 braindecode 的窗口数据集展平成 numpy 数组。
    X = np.stack(
        [windows_dataset[i][0] for i in range(len(windows_dataset))]
    ).astype(np.float32)
    y = np.array([windows_dataset[i][1] for i in range(len(windows_dataset))])
    print(f"X: {X.shape}, y: {y.shape}, class counts: {np.bincount(y)}")
    return X, y


@app.cell
def _(EEGBaseNet, X, device, n_chans, n_times, np, torch, y):
    from braindecode import EEGClassifier
    from sklearn.model_selection import StratifiedKFold, cross_validate
    from skorch.callbacks import EarlyStopping
    from skorch.dataset import ValidSplit

    # skorch 自动完成训练：train_split 从训练折里分层切出验证集用于早停，
    # 交叉验证留出的那一折即测试集；verbose=1 逐 epoch 打印 train/valid loss。
    clf = EEGClassifier(
        EEGBaseNet,
        module__f1=16,
        module__d=4,
        module__n_classes=2,
        module__in_channels=n_chans,
        module__input_window_samples=n_times,
        criterion=torch.nn.CrossEntropyLoss,
        optimizer=torch.optim.Adam,
        optimizer__lr=1e-3,
        batch_size=16,
        max_epochs=100,
        train_split=ValidSplit(0.2, stratified=True),
        callbacks=[EarlyStopping(patience=20)],
        device=device,
        verbose=1,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_validate(
        clf,
        X,
        y,
        cv=cv,
        scoring=["accuracy", "precision", "recall", "f1"],
        n_jobs=1,
    )
    for metric in ("accuracy", "precision", "recall", "f1"):
        values = scores[f"test_{metric}"]
        print(f"{metric:>9}: {values.mean() * 100:.2f} +- {values.std() * 100:.2f}%")
    return clf, scores


@app.cell
def _(windows_dataset):
    windows_dataset

    return


if __name__ == "__main__":
    app.run()
