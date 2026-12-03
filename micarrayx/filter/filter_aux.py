"""　フィルタ処理に関連した関数群
"""
import sys
import numpy as np
import numpy.random as npr
from numpy import hamming
from scipy import interpolate
import scipy
import math

# import matplotlib
# matplotlib.use('tkagg')
from matplotlib import pylab as plt

def estimate_correlation_r(spec1, spec2, win_size, step):
    # ch,frame,spec -> frame,spec,ch
    n_ch1 = spec1.shape[0]
    n_ch2 = spec2.shape[0]
    n_frame = spec1.shape[1]
    n_bin = spec1.shape[2]
    corr = np.zeros((n_frame, n_bin, n_ch1, n_ch2), dtype=complex)

    # out_corr: frame,spec,ch1,ch2
    for i in range(n_ch1):
        for j in range(n_ch2):
            corr[:, :, i, j] = (
                spec1[i]
                * spec2[j].conj()
                / (np.absolute(spec1[i]) * np.absolute(spec2[j]))
            )
    now_frame = 0
    out = []
    while now_frame + win_size <= n_frame:
        o = np.mean(corr[now_frame : now_frame + win_size], axis=0)
        np.max(o)
        out.append(o)
        now_frame += step

    return np.array(out)


def estimate_correlation(spec1, spec2, win_size, step):
    """Sample cross-covariance, shaped (block, bin, channel1, channel2).

    Wiener filtering needs covariance in the original signal units. Normalizing
    each channel to unit variance loses the gain needed to reconstruct a target.
    """
    spec1, spec2 = np.asarray(spec1), np.asarray(spec2)
    if spec1.ndim != 3 or spec2.ndim != 3 or spec1.shape[1:] != spec2.shape[1:]:
        raise ValueError("spectra must have matching frame and frequency axes")
    if int(win_size) != win_size or win_size < 2:
        raise ValueError("win_size must be an integer of at least 2")
    if int(step) != step or step <= 0:
        raise ValueError("step must be a positive integer")
    win_size, step = int(win_size), int(step)
    out = []
    for start in range(0, spec1.shape[1] - win_size + 1, step):
        s1 = spec1[:, start:start + win_size]
        s2 = spec2[:, start:start + win_size]
        s1 = s1 - s1.mean(axis=1, keepdims=True)
        s2 = s2 - s2.mean(axis=1, keepdims=True)
        out.append(np.einsum("ctf,dtf->fcd", s1, s2.conj()) / (win_size - 1))
    shape = (len(out), spec1.shape[2], spec1.shape[0], spec2.shape[0])
    return np.asarray(out, dtype=complex).reshape(shape)


def estimate_self_correlation(spec1):
    return estimate_correlation(spec1, spec1, spec1.shape[1], 1)


def get_beam_vec(tf_config, src_index):
    tf = tf_config["tf"][src_index]
    # print "# position:",tf["position"]
    mat = []
    for mic_index in range(tf["mat"].shape[0]):
        tf_mono = tf["mat"][mic_index]
        # print "# tf spectrogram:",tf_mono.shape
        mat.append(tf_mono)
    m = np.array(mat).T
    # mm=m/np.tile(np.sum(m.conj()*m,axis=1),(tf["mat"].shape[0],1)).T
    return m


def get_all_sidelobe(tf_config, w):
    sidelobe = {}
    for src_index in tf_config["tf"]:
        tf = tf_config["tf"][src_index]
        pos = tf["position"]
        th = math.atan2(pos[1], pos[0])  # -pi ~ pi
        a_vec = get_beam_vec(tf_config, src_index)
        g = np.sum(a_vec.conj() * w, axis=1)
        sidelobe[th] = g
    return sidelobe


def get_sidelobe(tf_config, w, freq_bin):
    sidelobes = get_all_sidelobe(tf_config, w)
    s = {}
    for th, g in list(sidelobes.items()):
        s[th] = g[freq_bin]
    return s


def get_beam_mat(tf_config, src_index):
    m = get_beam_vec(tf_config, src_index)
    x = np.zeros((m.shape[0], m.shape[1], m.shape[1]), dtype=complex)
    for fs in range(m.shape[0]):
        x[fs, :, :] = np.diag(m[fs])
    return x


def save_sidelobe(filename, tf_config, w, sf_bin, clear_flag=True):
    sidelobe = get_sidelobe(tf_config, w, sf_bin)
    thetas = []
    gains = []
    for theta, gain in list(sidelobe.items()):
        thetas.append(theta)
        gains.append(20 * np.log10(max(np.absolute(gain), 1e-20)))
    ## save
    if clear_flag:
        plt.clf()
    plt.plot(thetas, gains, "o")
    plt.savefig(filename)
