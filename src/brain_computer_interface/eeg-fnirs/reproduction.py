import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import numpy as np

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

    return pre_stimulus_baseline_correction, stim_events_to_annotations


@app.cell
def _(
    Preprocessor,
    dataset,
    exponential_moving_standardize,
    multiply,
    pre_stimulus_baseline_correction,
    preprocess,
    stim_events_to_annotations,
):
    low_cut_hz = 0.5  # low cut frequency for filtering
    high_cut_hz = 50  # high cut frequency for filtering
    # Parameters for exponential moving standardization
    factor_new = 1e-3
    init_block_size = 1000
    # Factor to convert from V to uV
    factor = 1e6
    # Length (in seconds) of the pre-stimulus window averaged into the baseline
    baseline_sec = 3

    preprocessors = [
        # Keep stimulus onsets as annotations before the stim channel is dropped
        Preprocessor(stim_events_to_annotations, apply_on_array=False),
        Preprocessor("pick_types", eeg=True, meg=False, stim=False),  # Keep EEG sensors
        Preprocessor(lambda data: multiply(data, factor)),  # Convert from V to uV
        Preprocessor("filter", l_freq=low_cut_hz, h_freq=high_cut_hz),  # Bandpass filter
        Preprocessor(
            pre_stimulus_baseline_correction,  # Pre-stimulus mean baseline
            apply_on_array=False,
            baseline_sec=baseline_sec,
        ),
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
def _():
    return


if __name__ == "__main__":
    app.run()
