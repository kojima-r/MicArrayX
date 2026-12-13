# -*- coding: utf-8 -*-
from scipy.fft import fft, ifft
import os
import wave
import array
import sys
import numpy as np
import numpy.random as npr
import math


WINDOW_TYPES = ("conj", "hamming", "hanning", "rectangle")
# HARK's constant for the CONJ window: arccos(1 - sqrt(2)) = 1.99787..., so
# the window equals 1/sqrt(2) at a quarter of its length.
HARK_CONJ_CONSTANT = 1.9979


def make_window(window_type, length):
    """Return an analysis window with HARK MultiFFT's definitions.

    window_type is "conj" (HARK's default 複素窓; real-valued despite its name),
    "hamming", "hanning" or "rectangle". CONJ follows the HARK document:
    w(k) = X(4k)                   for 0    <= k < L/4
           sqrt(1 - X(2L - 4k)^2)  for L/4  <= k < L/2
           sqrt(1 - X(4k - 2L)^2)  for L/2  <= k < 3L/4
           X(4L - 4k)              for 3L/4 <= k < L
    with X(m) = 0.5 - 0.5 cos(m C / L) and C = 1.9979. Its quarters are power
    complementary: w(k)^2 + w(L/2 - k)^2 = 1. Hamming/Hanning use L - 1 in the
    denominator like HARK and numpy.
    """
    name = str(window_type).lower()
    if name not in WINDOW_TYPES:
        raise ValueError(f"window must be one of {', '.join(WINDOW_TYPES)}")
    if isinstance(length, bool) or not isinstance(length, (int, np.integer)) or length <= 0:
        raise ValueError("window length must be a positive integer")
    length = int(length)
    if name == "hamming":
        return np.hamming(length)
    if name == "hanning":
        return np.hanning(length)
    if name == "rectangle":
        return np.ones(length)
    if length % 4:
        raise ValueError("The CONJ window length must be a multiple of 4")
    k = np.arange(length, dtype=float)

    def rise(m):
        return 0.5 - 0.5 * np.cos(m / length * HARK_CONJ_CONSTANT)

    quarter = length // 4
    window = np.empty(length)
    window[:quarter] = rise(4 * k[:quarter])
    window[quarter:2 * quarter] = np.sqrt(1 - rise(2 * length - 4 * k[quarter:2 * quarter]) ** 2)
    window[2 * quarter:3 * quarter] = np.sqrt(1 - rise(4 * k[2 * quarter:3 * quarter] - 2 * length) ** 2)
    window[3 * quarter:] = rise(4 * length - 4 * k[3 * quarter:])
    return window


def _window_and_step(win, step):
    win = np.asarray(win, dtype=float)
    if win.ndim != 1 or not len(win):
        raise ValueError("win must be a nonempty one-dimensional window")
    if not np.isfinite(step) or int(step) != step or not 0 < step <= len(win):
        raise ValueError("step must be an integer between 1 and the window length")
    return win, int(step)


def stft(x, win, step):
    """ STFT (Short Term Fourie Transform)

    一次元短時間フーリエ変換
    Args:
        x (ndarray): 入力信号(一次元信号)
        win (ndarray): 窓関数
        step (int):  シフト幅

    Returns:
        ndarray: STFTの結果：スペクトログラム(M x N)
        - N = 窓幅
        - l = 入力信号の長さ
        - M = [(l - N + step) / step)]

    """

    return fft(apply_window(x, win, step), axis=-1)


def istft(X, win, step):
    """ ISTFT (Short Term Fourie Transform)

    逆一次元短時間フーリエ変換，stft関数の逆変換を行う

    Args:
        X (ndarray): 入力信号(M x N　行列)
        win (ndarray): 窓関数
        step (int):  シフト幅

    Returns:
        ndarray: 逆変換後の信号(l)
        出力信号の長さ: l = [(M - 1) * step + N]

    """


    win, step = _window_and_step(win, step)
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[1] != len(win):
        raise ValueError("FFT length and window length are different")
    M, N = X.shape
    if M == 0:
        return np.empty(0, dtype=float)

    l = int((M - 1) * step + N)
    x = np.zeros(l, dtype=float)
    wsum = np.zeros(l, dtype=float)
    for m in range(M):
        start = int(step * m)
        ### 滑らかな接続
        x[start : start + N] = x[start : start + N] + ifft(X[m, :]).real * win
        # Both analysis and synthesis apply the window, so divide by win**2.
        wsum[start : start + N] += win ** 2
    pos = wsum != 0
    ### 窓分のスケール合わせ
    x[pos] /= wsum[pos]
    return x


def apply_window(x, win, step):
    """ 窓関数の適用

    スライディングウィンドウを用いて窓関数を適用

    Args:
        x (ndarray): 入力信号(一次元信号)
        win (ndarray): 窓関数
        step (int):  シフト幅

    Returns:
        ndarray: STFTの結果：スペクトログラム(M x N)
        - N = 窓幅
        - l = 入力信号の長さ
        - M = [(l - N + step) / step)]

    """


    win, step = _window_and_step(win, step)
    x = np.asarray(x)
    if x.ndim != 1:
        raise ValueError("x must be one-dimensional")
    l = len(x)
    N = len(win)
    if l == 0:
        return np.empty((0, N), dtype=float)
    M = max(1, 1 + int(np.ceil((l - N) / step)))

    new_x = np.zeros(N + ((M - 1) * step), dtype=float)
    new_x[:l] = x  # zero padding

    X = np.zeros([M, N], dtype=float)
    for m in range(M):
        start = step * m
        X[m, :] = new_x[start : start + N] * win
    return X


def read_mch_wave(filename):
    """ 多チャンネルwavファイルの読み込み

    Args:
        filename (str): 入力信号(一次元信号)

    Returns:
        Dict[str,Obj]: wavファイルの読み込み
        -  nchannels    : チャンネル数
        -  sample_width : 1サンプルあたりのバイト数, e.g., 2byte(16bit), 3byte(24bit)
        -  framerate    : フレームレート
        -  nframes      : サンプル数
        -  params       : パラメータ一覧をタプル
        -  duration     : 秒
        -  wav          : 波形データnch x nframe
    """


    with wave.open(os.fspath(filename), "rb") as wr:
        raw = wr.readframes(wr.getnframes())
        params = wr.getparams()
    width = params.sampwidth
    if width == 1:
        wavdata = np.frombuffer(raw, dtype=np.uint8).astype(np.int16) - 128
    elif width in (2, 4):
        wavdata = np.frombuffer(raw, dtype=f"<i{width}")
    elif width == 3:
        packed = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        wavdata = packed[:, 0] | (packed[:, 1] << 8) | (packed[:, 2] << 16)
        wavdata = (wavdata ^ 0x800000) - 0x800000  # Sign extend 24-bit PCM.
    else:
        raise ValueError("unsupported PCM sample width")
    data = {
        "nchannels": params.nchannels, "sample_width": width,
        "framerate": params.framerate, "nframes": params.nframes,
        "params": params, "duration": params.nframes / params.framerate,
        "wav": wavdata.reshape(-1, params.nchannels).T.copy(),
    }
    return data


def save_mch_wave(
    mix_wavdata, output_filename, sample_width=2, params=None, framerate=16000
):
    """ 多チャンネルwavファイルの保存

    Args:
        mix_wavdata: 波形データnch x nframe
        output_filename (str): 入力信号(一次元信号)
        sample_width (int): 1サンプルあたりのバイト数, e.g., 2byte(16bit), 3byte(24bit)
        params (List): その他パラメータ一覧をタプル
        framerate (int): フレームレート

    """


    data = np.asarray(mix_wavdata)
    if data.ndim == 1:
        data = data[None, :]
    if data.ndim != 2 or data.shape[0] == 0 or not np.isfinite(data).all():
        raise ValueError("wave data must be a finite channel-by-sample array")
    if params is not None:
        sample_width, framerate = params[1:3]
    if sample_width not in (1, 2, 3, 4):
        raise ValueError("sample_width must be 1, 2, 3, or 4")
    limit = 2 ** (8 * sample_width - 1)
    samples = np.clip(data.T.ravel(), -limit, limit - 1).astype(np.int64)
    if sample_width == 1:
        raw = (samples + 128).astype(np.uint8).tobytes()
    elif sample_width == 3:
        raw = ((samples[:, None] >> np.array([0, 8, 16])) & 255).astype(np.uint8).tobytes()
    else:
        raw = samples.astype(f"<i{sample_width}").tobytes()
    with wave.open(os.fspath(output_filename), "wb") as ww:
        ww.setnchannels(data.shape[0])
        ww.setsampwidth(sample_width)
        ww.setframerate(framerate)
        ww.writeframes(raw)


def make_full_spectrogram(spec, fft_len=None):
    """ stft_mch で変換した結果の半分の周波数パワーから全体の周波数パワーを再構成

    Args:
        spec : 周波数スペクトログラム: nch x freqency_bin
        fft_len (int): 元のFFT長。省略時は偶数長とみなす。

    Return:
        周波数スペクトログラム: nch x (freqency_bin x 2)

    """

    spec = np.asarray(spec)
    if fft_len is None:
        fft_len = 2 * (spec.shape[-1] - 1)
    if spec.shape[-1] != fft_len // 2 + 1:
        raise ValueError("spectrum does not match fft_len")
    # Odd FFTs have no Nyquist bin; include the final positive-frequency bin.
    stop = -2 if fft_len % 2 == 0 else -1
    return np.concatenate([spec, spec[..., stop:0:-1].conj()], axis=-1)


def stft_mch(data, win, step):
    """ 多チャンネルSTFT(stft関数の多チャンネル版)

    一次元短時間フーリエ変換
    Args:
        x (ndarray): 多チャンネル入力信号(Cチャンネルx サンプル数)
        win (ndarray): 窓関数
        step (int):  シフト幅

    Returns:
        ndarray: STFTの結果：スペクトログラム(C x M x N//2+1)
        - N = 窓幅
        - l = 入力信号の長さ
        - M = [(l - N + step) / step)]
    
    Note:
        出力は半分なので注意

    """
    fftLen = len(win)
    out_spec = []
    ### STFT
    for m in range(data.shape[0]):
        spectrogram = stft(data[m, :], win, step)
        spec = spectrogram[:, : fftLen // 2 + 1]
        out_spec.append(spec)
    mch_spec = np.stack(out_spec, axis=0)
    return mch_spec


def istft_mch(data, win, step):
    """ 多チャンネルISTFT (Short Term Fourie Transform)

    逆一次元短時間フーリエ変換
    stft_mch関数の逆元

    Args:
        X (ndarray): 入力信号(C x M x N//2+1　行列)
        win (ndarray): 窓関数
        step (int):  シフト幅

    Returns:
        ndarray: 逆変換後の信号(C x l)
        - 出力信号の長さ: l = [(M - 1) * step + N]

    """


    fftLen = len(win)
    out_wav = []
    ### STFT
    for m in range(data.shape[0]):
        spec = data[m, :, :]
        full_spec = make_full_spectrogram(spec, fftLen)
        resyn_wav = istft(full_spec, win, step)
        out_wav.append(resyn_wav)
    mch_wav = np.stack(out_wav, axis=0)
    return mch_wav


def diff_direction(theta1, theta2):
    """ 角度差分
    Args:
        theta1 (float): theta1
        theta2 (float): theta2

    Returns:
        float: 最短の角度差（0 <= dtheta <= pi）

    """
    return abs((theta1 - theta2 + math.pi) % (2 * math.pi) - math.pi)


def nearest_direction_index(tf_config, theta):
    """ 最も近い伝達関数のインデックスを取得
    
    Args:
        tf_config (Dict): HARK_TF_PARSERで取得できる関数
        theta (float): 角度(rad)

    Returns:
        int: 伝達関数インデックス（このインデクスを使ってインデクスを取得できる）

    """
    nearest_theta = math.inf
    nearest_index = None
    for key_index, value in list(tf_config["tf"].items()):
        pos = value["position"]
        th = math.atan2(pos[1], pos[0])  # -pi ~ pi
        dtheta = diff_direction(theta, th)
        if dtheta < nearest_theta:
            nearest_theta = dtheta
            nearest_index = key_index

    return nearest_index


def nearest_position_index(tf_config, target_pos):
    """ 最も近い伝達関数のインデックスを取得
    
    Args:
        tf_config (Dict): HARK_TF_PARSERで取得できる関数
        target (ndarray): 座標３次元ndarrayで指定

    Returns:
        int: 伝達関数インデックス（このインデクスを使ってインデクスを取得できる）

    """
    nearest_index = None
    nearest_d = None
    for key_index, value in list(tf_config["tf"].items()):
        pos = value["position"]
        d = np.sum((np.asarray(pos) - target_pos) ** 2)
        if nearest_d is None or d < nearest_d:
            nearest_d = d
            nearest_index = key_index
    return nearest_index


def range_direction_index(tf_config, theta, range_theta):
    """ 指定した角度範囲内の伝達関数のインデックスのリストを取得
    
    Args:
        tf_config (Dict): HARK_TF_PARSERで取得できる関数
        theta (float): 角度(rad)
        range_theta (float): 角度(rad)

    Returns:
        List[int]: 伝達関数インデックスのリスト（このインデクスを使ってインデクスを取得できる）

    """
 
    nearest_theta = math.pi
    ret_indeces = []
    for key_index, value in list(tf_config["tf"].items()):
        pos = value["position"]
        th = math.atan2(pos[1], pos[0])  # -pi ~ pi
        dtheta = diff_direction(theta, th)
        if dtheta <= range_theta:
            ret_indeces.append(key_index)
    return ret_indeces

