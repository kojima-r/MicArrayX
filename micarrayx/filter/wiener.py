# -*- coding: utf-8 -*-
""" command: micarrayx-filter-wiener
"""
import sys
import numpy as np
import numpy.random as npr
from numpy import hamming
from scipy import interpolate
import scipy

import matplotlib

matplotlib.use("Agg")
import sys
import numpy as np

import seaborn as sns

sns.set()
import matplotlib.pyplot as plt
import matplotlib.cm as cm

from optparse import OptionParser
import micarrayx
from hark_tf.read_mat import read_hark_tf
from hark_tf.read_param import read_hark_tf_param

from micarrayx.filter.filter_aux import estimate_correlation, estimate_self_correlation, get_beam_vec, save_sidelobe


def apply_filter_freq(spec1, w):
    wh = w.conj().T

    axis_ch = 0
    if len(wh.shape) == 3:
        # wh: nch(output),nch, freq_bin
        axis_ch = 1
        out_spec = np.zeros(
            (spec1.shape[1], wh.shape[0], spec1.shape[2]), dtype=complex
        )
    else:
        # wh: nch, freq_bin
        out_spec = np.zeros((spec1.shape[1], spec1.shape[2]), dtype=complex)
    for t in range(spec1.shape[1]):
        oo = wh * spec1[:, t, :]
        out_spec[t, :] = oo.sum(axis=axis_ch)
    if len(wh.shape) == 3:
        return out_spec.transpose(1, 0, 2)
    else:
        return np.array([out_spec])


def wiener_filter_freq(spec1, spec2, win_size=None, r_step=1):
    spec1_temp = spec1
    spec2_temp = spec2
    nframe = spec1.shape[1]
    if spec1.shape[1] != spec2.shape[1]:
        nframe1 = spec1.shape[1]
        nframe2 = spec2.shape[1]
        nframe = min(nframe1, nframe2)
        spec1_temp = spec1[:, 0:nframe, :]
        spec2_temp = spec2[:, 0:nframe, :]
    if win_size == None:
        win_size = nframe
    rz = estimate_correlation(spec1_temp, spec1_temp, win_size, r_step)
    rzd = estimate_correlation(spec1_temp, spec2_temp, win_size, r_step)
    if len(rz) == 0:
        raise ValueError("win_size exceeds the number of available frames")
    # This API returns one stationary filter; average estimates over blocks.
    # Only remove the block axis, preserving single channels and single bins.
    rz, rzd = rz.mean(axis=0), rzd.mean(axis=0)
    w = np.empty_like(rzd)
    for i in range(rzd.shape[0]):
        # Least squares also handles silent or linearly dependent channels.
        w[i] = np.linalg.lstsq(rz[i], rzd[i], rcond=None)[0]
    if w.shape[-1] == 1:
        w = w[..., 0]
    return w, rz, rzd


def wiener_filter_eigen(spec1, spec2, win_size=None, r_step=1):
    """Multichannel Wiener gain I - R_noise @ pinv(R_observed).

    This equals the generalized-eigenvalue formulation for nonsingular
    covariances and also remains defined for silent or dependent channels.
    """
    spec1_temp = spec1
    spec2_temp = spec2
    nframe = spec1.shape[1]
    if spec1.shape[1] != spec2.shape[1]:
        nframe1 = spec1.shape[1]
        nframe2 = spec2.shape[1]
        nframe = min(nframe1, nframe2)
        spec1_temp = spec1[:, 0:nframe, :]
        spec2_temp = spec2[:, 0:nframe, :]
    if win_size == None:
        win_size = nframe

    r1 = estimate_correlation(spec1_temp, spec1_temp, win_size, r_step)
    r2 = estimate_correlation(spec2_temp, spec2_temp, win_size, r_step)
    # r1=estimate_self_correlation(spec1_temp)
    # r2=estimate_self_correlation(spec2_temp)
    if spec1.shape[0] != spec2.shape[0]:
        raise ValueError("noise and observed spectra must have the same channels")
    return np.eye(spec1.shape[0]) - r2 @ np.linalg.pinv(r1, hermitian=True)


def apply_filter_eigen(spec1, w):
    if w.shape[0] not in (1, spec1.shape[1]):
        raise ValueError("filter must contain one block or one block per frame")
    out_spec = np.zeros((spec1.shape[0], spec1.shape[1], spec1.shape[2]), dtype=complex)
    for frame in range(spec1.shape[1]):
        for freq_bin in range(spec1.shape[2]):
            block = 0 if w.shape[0] == 1 else frame
            oo = w[block, freq_bin, :].dot(spec1[:, frame, freq_bin])
            out_spec[:, frame, freq_bin] = oo
    return out_spec


def steer_wiener_filter(weights, tf_config, theta, *, eigen=False):
    """Steer a learned zero-degree Wiener filter by a HARK relative phase.

    theta is an azimuth in degrees; the nearest available direction is used.
    The learned reference/noise statistics are retained. For ordinary weights,
    w_theta = D w_0; for a multichannel eigen filter, G_theta = D G_0 D^H.
    D contains the steering phases relative to the nearest zero-degree entry.
    Frequency axes begin at DC. Zero degrees returns unchanged coefficients.
    """
    if not np.isfinite(theta):
        raise ValueError("theta must be finite")
    weights = np.asarray(weights)
    if (eigen and (weights.ndim != 4 or weights.shape[2] != weights.shape[3])) or (
        not eigen and weights.ndim not in (2, 3)
    ):
        raise ValueError("invalid Wiener filter shape")
    if theta % 360 == 0:
        return weights.copy()
    origin = micarrayx.nearest_direction_index(tf_config, 0)
    target = micarrayx.nearest_direction_index(tf_config, np.deg2rad(theta))
    if origin is None or target is None:
        raise ValueError("transfer functions must contain direction candidates")
    baseline = get_beam_vec(tf_config, origin)
    steering = get_beam_vec(tf_config, target)
    nfreq, channels = weights.shape[1:3] if eigen else weights.shape[:2]
    if (baseline.shape != steering.shape or baseline.shape[0] < nfreq
            or baseline.shape[1] != channels):
        raise ValueError("transfer functions must match the filter channels and frequency bins")
    baseline, steering = baseline[:nfreq], steering[:nfreq]
    relative = np.ones((nfreq, channels), dtype=complex)
    valid = (np.abs(baseline) > 0) & (np.abs(steering) > 0)
    # A zero transfer coefficient has no defined phase; keep that coefficient.
    relative[valid] = np.exp(1j * (np.angle(steering[valid]) - np.angle(baseline[valid])))
    if eigen:
        return weights * relative[None, :, :, None] * relative.conj()[None, :, None, :]
    if weights.ndim == 3:
        relative = relative[:, :, None]
    return weights * relative


def main():
    parser = OptionParser(usage="%prog [options] SRC_WAV REFERENCE_WAV [REFERENCE_WAV ...]")
    parser.add_option(
        "-t",
        "--tf",
        dest="tf",
        help="tf.zip(HARK2 transfer function file>",
        default=None,
        type=str,
        metavar="TF",
    )
    parser.add_option(
        "-e", "--noise", dest="noise", help="", default=None, type=str, metavar="FILE"
    )
    parser.add_option(
        "--theta", dest="theta", type="float", default=0.0, metavar="DEGREES",
        help="target azimuth relative to the learned 0-degree filter (default: 0); requires --tf for nonzero angles",
    )
    (options, args) = parser.parse_args()
    if not np.isfinite(options.theta):
        parser.error("--theta must be finite")
    if options.theta % 360 != 0 and options.tf is None:
        parser.error("--tf is required when --theta is not zero")

    # argv check
    if len(args) < 2:
        parser.error("source WAV and at least one reference WAV are required")
    # read tf
    npr.seed(1234)

    # read wav (src)
    wav_filename1 = args[0]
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

    # read wav (desired)
    wav_data_list = []
    for wav_filename2 in args[1:]:
        print("... reading", wav_filename2)
        wav_data2 = micarrayx.read_mch_wave(wav_filename2)
        wav2 = wav_data2["wav"] / 32767.0
        fs2 = wav_data2["framerate"]
        nch2 = wav_data2["nchannels"]
        # print info
        print("# channel num : ", nch2)
        print("# sample size : ", wav2.shape)
        print("# sampling rate : ", fs2)
        print("# sec : ", wav_data2["duration"])
        wav_data_list.append(wav2)
    wav2 = np.vstack(wav_data_list)
    print(wav2.shape)
    # reading data
    fftLen = 512
    step = 160  # fftLen / 4
    df = fs1 * 1.0 / fftLen
    # cutoff bin
    min_freq = 0
    max_freq = 10000
    min_freq_bin = int(np.ceil(min_freq / df))
    max_freq_bin = int(np.floor(max_freq / df))
    sidelobe_freq_bin = int(np.floor(2000 / df))
    print("# min freq:", min_freq)
    print("# max freq:", max_freq)
    print("# min fft bin:", min_freq_bin)
    print("# max fft bin:", max_freq_bin)

    # STFT
    win = hamming(fftLen)  # ハミング窓
    spec1 = micarrayx.stft_mch(wav1, win, step)
    spec2 = micarrayx.stft_mch(wav2, win, step)
    ##
    ##
    nframe1 = spec1.shape[1]
    nframe2 = spec2.shape[1]
    nframe = min(nframe1, nframe2)
    spec1_temp = spec1[:, 0:nframe, min_freq_bin:max_freq_bin]
    spec2_temp = spec2[:, 0:nframe, min_freq_bin:max_freq_bin]

    if options.noise is not None:
        w = wiener_filter_eigen(spec1_temp, spec2_temp, win_size=nframe, r_step=1)
        if options.theta % 360 != 0:
            w = steer_wiener_filter(w, read_hark_tf(options.tf), options.theta, eigen=True)
            print("# target azimuth:", options.theta, "degrees")
        print("# filter:", w.shape)
        out_spec = apply_filter_eigen(spec1_temp, w)
        # ISTFT
        full_spec = np.zeros((out_spec.shape[0], nframe, spec1.shape[2]), dtype=complex)
        full_spec[:, :, min_freq_bin:max_freq_bin] = out_spec
        recons = micarrayx.istft_mch(full_spec, win, step)
        micarrayx.save_mch_wave(recons * 32767.0, "recons_eigen.wav", framerate=fs1)
        return
    # print spec1_temp.shape
    # print spec2_temp.shape
    # win_size=50
    # spec[ch, frame, freq_bin]
    # w[ch2,ch1]
    w, _, _ = wiener_filter_freq(spec1_temp, spec2_temp, win_size=nframe, r_step=1)
    print("# filter:", w.shape)
    if options.tf is not None:
        tf_config = read_hark_tf(options.tf)
        if options.theta % 360 != 0:
            w = steer_wiener_filter(w, tf_config, options.theta)
            print("# target azimuth:", options.theta, "degrees")
        if len(w.shape) == 3:
            for i in range(w.shape[-1]):
                save_sidelobe(
                    "sidelobe_wiener%i.png" % (i + 1),
                    tf_config,
                    w[:, :, i],
                    sidelobe_freq_bin,
                )
        else:
            save_sidelobe("sidelobe_wiener.png", tf_config, w, sidelobe_freq_bin)
    # filter
    out_spec = apply_filter_freq(spec1_temp, w)
    # ISTFT
    full_spec = np.zeros((out_spec.shape[0], nframe, spec1.shape[2]), dtype=complex)
    full_spec[:, :, min_freq_bin:max_freq_bin] = out_spec
    recons = micarrayx.istft_mch(full_spec, win, step)

    # recons.reshape((recons.shape[0],1))
    micarrayx.save_mch_wave(recons * 32767.0, "recons_wiener.wav", framerate=fs1)

if __name__ == "__main__":
    main()
