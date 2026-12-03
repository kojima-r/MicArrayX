# -*- coding: utf-8 -*-
"""Frequency-domain GSC filtering and the micarrayx-filter-gsc command."""
from numpy import hamming
import argparse
import numpy as np
import numpy.random as npr
import math

import micarrayx
from hark_tf.read_mat import read_hark_tf
from hark_tf.read_param import read_hark_tf_param
from micarrayx.filter import wiener
from micarrayx.filter.filter_aux import (
    estimate_self_correlation,
    get_beam_vec,
    save_sidelobe,
)


def get_blocking_mat(n):
    x = np.identity(n)[:-1, :] - np.identity(n)[1:, :]
    return x

def beamforming_ds(tf_config, spec, n_theta=18):
    """ Delay-sum beamforming
    Args:
        tf_config (Dict): HARK_TF_PARSERで取得できる関数
        spec (ndarray): 入力信号(channel x #frame x frequency_bin)
        n_theta (int): 角度の分割数

    Returns:
        ndarray: 出力信号(方向分割数(n_theta) x #frame x frequency_bin)


    """
    nch = spec.shape[0]
    nframe = spec.shape[1]
    nfreq_bin = spec.shape[2]
    dtheta=360/n_theta
    theta_list = [j*dtheta / 180.0 * math.pi for j in range(n_theta)]
    result=[]
    for theta in theta_list:
        index = micarrayx.nearest_direction_index(tf_config, theta)
        a_vec = get_beam_vec(tf_config, index)
        ds_vec = np.divide(a_vec.conj(), np.abs(a_vec),
                           out=np.zeros_like(a_vec), where=np.abs(a_vec) > 0)
        ds_freq = np.zeros((nframe, nfreq_bin), dtype=complex)
        for t in range(nframe):
            for freq_bin in range(nfreq_bin):
                ds_freq[t,freq_bin] = np.dot(ds_vec[freq_bin,:], spec[:, t, freq_bin]) / nch
                #ds_freq[t,freq_bin] = np.dot(a_vec.conj()[freq_bin, :], spec[:, t, freq_bin]) / nch
        result.append(ds_freq)
    return result

class GSCFilter:
    """Fit/apply frequency-domain GSC to (channel, frame, frequency) spectra.

    Steering, blocking, covariance estimation and cancellation belong here.
    mode='ds' uses a delay-and-sum fixed beam; mode='mv' estimates a minimum-
    variance fixed beam. Before fit(), either mode applies the fixed DS beam.
    mv_fallback=True uses DS in bins whose covariance cannot define an MV beam,
    allowing a stream to resume immediately after silence.
    """

    def __init__(self, tf_config, *, theta=0.0, direction_id=None, mode="ds", mv_fallback=False):
        if not np.isfinite(theta):
            raise ValueError("theta must be finite")
        if mode not in ("ds", "mv"):
            raise ValueError("mode must be ds or mv")
        if not tf_config.get("tf"):
            raise ValueError("transfer functions must contain direction candidates")
        self.theta, self.mode = float(theta), mode
        self.tf_config = tf_config
        self.mv_fallback = bool(mv_fallback)
        if direction_id is not None and direction_id not in tf_config["tf"]:
            raise ValueError("direction_id must identify a transfer-function direction")
        # MUSIC already selects a complete 3-D candidate. Preserve its elevation
        # instead of selecting a second candidate by azimuth alone.
        self.src_index = (direction_id if direction_id is not None else
                          micarrayx.nearest_direction_index(tf_config, math.radians(theta)))
        self.steering = np.asarray(get_beam_vec(tf_config, self.src_index), dtype=complex)
        if (self.steering.ndim != 2 or self.steering.shape[1] < 2
                or self.steering.shape[0] < 2 or not np.isfinite(self.steering).all()):
            raise ValueError("transfer functions must have finite multichannel frequency data")
        self.n_frequency_bins, self.channels = self.steering.shape
        self.phase = np.divide(self.steering, np.abs(self.steering),
                               out=np.zeros_like(self.steering), where=np.abs(self.steering) > 0)
        self.blocking = get_blocking_mat(self.channels)
        self._blocking_transfer = self.blocking[None, :, :] * self.phase.conj()[:, None, :]
        self.reset()

    def reset(self):
        """Return to a fixed DS beam with no learned cancellation."""
        self.fixed_weights = self.phase / self.channels
        self.canceller_weights = np.zeros((self.n_frequency_bins, self.channels - 1), complex)
        self.weights = self.fixed_weights.copy()
        self.fitted = False

    def retarget(self, direction_id, *, training_spec=None):
        """Steer this filter again, optionally refitting from retained spectra.

        Coefficients depend on the target's blocking matrix, so a changed
        direction is refitted from the stream's existing training window.
        Steering and coefficient computation stay in this algorithm module.
        """
        if direction_id not in self.tf_config["tf"]:
            raise ValueError("direction_id must identify a transfer-function direction")
        if direction_id == self.src_index:
            return self
        candidate = GSCFilter(self.tf_config, direction_id=direction_id, mode=self.mode,
                              mv_fallback=self.mv_fallback)
        if (candidate.channels, candidate.n_frequency_bins) != (self.channels, self.n_frequency_bins):
            raise ValueError("new direction must preserve channels and frequency bins")
        if training_spec is not None:
            candidate.fit(training_spec)
        for name in ("src_index", "steering", "phase", "_blocking_transfer",
                     "fixed_weights", "canceller_weights", "weights", "fitted"):
            setattr(self, name, getattr(candidate, name))
        x, y, _ = self.tf_config["tf"][direction_id]["position"]
        self.theta = math.degrees(math.atan2(y, x))
        return self

    def _check_spec(self, spec):
        spec = np.asarray(spec)
        if (spec.ndim != 3 or spec.shape[0] != self.channels
                or spec.shape[2] != self.n_frequency_bins):
            raise ValueError("spectra must match the transfer-function channels and frequency bins")
        if not np.isfinite(spec).all():
            raise ValueError("spectra must be finite")
        return spec

    def blocked_spectrum(self, spec):
        """Align target phases and form adjacent-channel noise references."""
        spec = self._check_spec(spec)
        return np.einsum("fkc,ctf->ktf", self._blocking_transfer, spec)

    def fit(self, spec):
        """Learn fixed and adaptive cancellation coefficients from complete frames."""
        spec = self._check_spec(spec)
        if spec.shape[1] < 2:
            raise ValueError("GSC training requires at least two STFT frames")
        if self.mode == "mv":
            covariance = estimate_self_correlation(spec)[0]
            inverse = np.linalg.pinv(covariance, hermitian=True)
            numerator = np.einsum("fij,fj->fi", inverse, self.steering)
            denominator = np.einsum("fi,fi->f", self.steering.conj(), numerator)
            self.fixed_weights = np.divide(
                numerator, denominator[:, None],
                out=self.phase / self.channels if self.mv_fallback else np.zeros_like(numerator),
                where=np.abs(denominator[:, None]) > 1e-20,
            )
        else:
            self.fixed_weights = self.phase / self.channels
        blocked = self.blocked_spectrum(spec)
        fixed = wiener.apply_filter_freq(spec, self.fixed_weights)
        self.canceller_weights, _, _ = wiener.wiener_filter_freq(blocked, fixed)
        cancellation = np.einsum("fkc,fk->fc", self._blocking_transfer.conj(), self.canceller_weights)
        self.weights = self.fixed_weights - cancellation
        self.fitted = True
        return self

    def apply(self, spec):
        """Apply the current weights; return (1, frame, frequency) spectra."""
        return wiener.apply_filter_freq(self._check_spec(spec), self.weights)

    def components(self, spec):
        """Return output, fixed beam, cancelled noise and blocked spectra."""
        spec = self._check_spec(spec)
        blocked = self.blocked_spectrum(spec)
        fixed = wiener.apply_filter_freq(spec, self.fixed_weights)
        cancelled = wiener.apply_filter_freq(blocked, self.canceller_weights)
        return {"output": fixed - cancelled, "fixed": fixed,
                "cancelled": cancelled, "blocked": blocked}


def main():
    parser = argparse.ArgumentParser(description="GSC beamforming toward a selected azimuth")
    parser.add_argument("tf_filename", help="HARK transfer-function archive (.zip)")
    parser.add_argument("wav_filename", help="multichannel input WAV")
    parser.add_argument("--theta", type=float, default=0.0,
                        help="target azimuth in degrees (0: front; default: 0)")
    args = parser.parse_args()
    if not np.isfinite(args.theta):
        parser.error("--theta must be finite")
    #
    npr.seed(1234)
    tf_filename = args.tf_filename
    tf_config = read_hark_tf(tf_filename)
    ds_filter = GSCFilter(tf_config, theta=args.theta, mode="ds")
    mv_filter = GSCFilter(tf_config, theta=args.theta, mode="mv")
    mic_pos = read_hark_tf_param(tf_filename)
    print("# target azimuth:", args.theta, "degrees; direction index:", ds_filter.src_index)
    print("# mic positions:", mic_pos)
    ###
    ### apply
    ###
    wav_filename1 = args.wav_filename
    print("... reading", wav_filename1)
    wav_data1 = micarrayx.read_mch_wave(wav_filename1)
    wav1 = wav_data1["wav"] / 32767.0
    fs1 = wav_data1["framerate"]
    nch1 = wav_data1["nchannels"]
    # print info
    print("# channel num : ", nch1)
    print("# sample size : ", wav1.shape)
    print("# sampling rate : ", fs1)
    print("# sec : ", wav_data1["duration"])
    #
    # STFT
    fftLen = 512
    step = 128  # 160
    df = fs1 * 1.0 / fftLen
    # cutoff bin
    min_freq = 0
    max_freq = 10000
    min_freq_bin = int(np.ceil(min_freq / df))
    max_freq_bin = int(np.floor(max_freq / df))
    print("# min freq:", min_freq)
    print("# max freq:", max_freq)
    print("# min fft bin:", min_freq_bin)
    print("# max fft bin:", max_freq_bin)

    #
    win = hamming(fftLen)  # ハミング窓
    spec1 = micarrayx.stft_mch(wav1, win, step)
    sidelobe_freq_bin = int(np.floor(2000 / df))
    ds = ds_filter.fit(spec1).components(spec1)
    mv = mv_filter.fit(spec1).components(spec1)
    save_sidelobe("sidelobe_ds.png", tf_config, ds_filter.steering, sidelobe_freq_bin)
    save_sidelobe("sidelobe_gsc_ds.png", tf_config, ds_filter.weights, sidelobe_freq_bin, clear_flag=False)
    save_sidelobe("sidelobe_mv.png", tf_config, mv_filter.fixed_weights, sidelobe_freq_bin)
    save_sidelobe("sidelobe_gsc_mv.png", tf_config, mv_filter.weights, sidelobe_freq_bin, clear_flag=False)
    outputs = {"mv.wav": mv["fixed"], "ds.wav": ds["fixed"],
               "y_ds.wav": ds["cancelled"], "y_mv.wav": mv["cancelled"],
               "gsc_ds.wav": ds["output"], "gsc_mv.wav": mv["output"], "b.wav": ds["blocked"]}
    for filename, spectrum in outputs.items():
        waveform = micarrayx.istft_mch(spectrum, win, step)
        micarrayx.save_mch_wave(waveform * 32767.0, filename, framerate=fs1)

if __name__ == "__main__":
    main()
