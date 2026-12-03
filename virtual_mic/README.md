# ALSA仮想マイクとオンラインMUSIC定位

`snd-aloop` がロード済みのLinuxで、WAVを仮想マイクへ送信し、
受信した多チャンネル信号を逐次的に定位します。

```text
PCM WAV → PyAudio送信 → hw:Loopback,0,0
                                 ↓ snd-aloop
JSONL ← オンラインMUSIC ← PyAudio受信 ← hw:Loopback,1,0
```

PCMデバイス0の**再生**とデバイス1の**録音**を、同じサブデバイス番号で接続します。
生成するALSA名は `micarrayx_playback` と `micarrayx_capture` です。
カーネル側の仮想サウンドカードは導入済みの `snd-aloop` を利用し、
Pythonからその送受信PCMに名前を付けます。

## 準備

リポジトリのルートで実行します。

```sh
# 既存の開発用conda環境を使用する場合
conda activate micarrayx-test
conda install -c conda-forge pyaudio
python -m pip install -e .
```

通常のPython環境では、PortAudioの開発ファイルをインストールしてから
`python -m pip install -e '.[online]'` を実行してください。
Debian/UbuntuではPortAudioのパッケージ名は `portaudio19-dev` です。
既存のオフライン機能にはPyAudioは不要です。

今回の環境構築・動作確認では、以下のコマンドを使用しました。
すべてが各環境で必須というわけではなく、既存のインストール状況やアクセス権に応じて適用します。

```sh
conda install -c conda-forge pyaudio
sudo apt install portaudio19-dev
sudo usermod -aG audio "$USER"
conda install -c conda-forge alsa-plugins
```

- `pyaudio`：オンラインの音声送受信に必要なPythonパッケージです。
- `portaudio19-dev`：PortAudioの開発ファイルです。pipでPyAudioをビルドする場合などに必要です。
  condaでPyAudioとその依存ライブラリが揃っている場合は、別途不要なことがあります。
- `usermod -aG audio`：現在のユーザーを `audio` グループへ追加します。
  `/dev/snd` の利用にこのグループの権限が必要な環境で使用します。
- `alsa-plugins`：conda環境にALSAプラグインを追加します。
  必要性は利用するALSAのPCM設定に依存します。

`cat /proc/asound/cards`、`aplay -l`、`arecord -l` でLoopbackカードを確認します。
使用ユーザーに `/dev/snd/controlC*` と該当する `/dev/snd/pcmC*` の
読み書き権限が必要です。カードが `/proc/asound/cards` にあってもPyAudioや
`aplay -l` に表示されない場合は、`id` と `ls -l /dev/snd` で
`audio` グループ等のアクセス権を確認してください。
グループ追加前から動いているプロセスには古いグループ情報が残ります。
再ログインするか `sg audio -c '実行コマンド'` で新しいグループを適用して実行します。

## 個別に送信・受信する

まずALSA設定を生成します。`~/.asoundrc` やシステムの既定デバイスは変更しません。

```sh
python virtual_mic/create_virtual_mic.py
export ALSA_CONFIG_PATH="$PWD/virtual_mic/asound.conf"
python virtual_mic/play_wav.py --list-devices
```

別のカードID・サブデバイスを使う場合は、例えば
`--card Loopback --subdevice 2` を生成時に指定します。
`--subdevice` はモジュールが実際に用意した範囲内で指定してください。
`--output` で設定の保存先、`--alsa-base` でシステムのALSA基本設定の位置も変更できます。

以下の受信・送信を**別のターミナル**で実行します。
両方のターミナルで同じPython環境と `ALSA_CONFIG_PATH` を使用してください。

1. 受信側を先に起動します。

   ```sh
   export ALSA_CONFIG_PATH="$PWD/virtual_mic/asound.conf"
   python -m micarrayx.online.localize sample/tamago_rectf.zip \
       --device micarrayx_capture --music-src-num 1 --thresh 33 \
       --output online_music.jsonl --spectrum
   ```

2. 送信側で多チャンネルWAVを流します。

   ```sh
   export ALSA_CONFIG_PATH="$PWD/virtual_mic/asound.conf"
   python virtual_mic/play_wav.py sample/jinsei_recons.wav --loop
   ```

`--loop` を外すと一度だけ再生します。`Ctrl-C` で停止します。
送信はPyAudioのブロッキング書き込みで、デバイスの速度に合わせて進みます。
通常終了時は出力バッファ相当の無音を追加送信し、ALSAの停止処理でWAV末尾が欠けることを防ぎます。
送信終了後も受信側は動き続けるため、`Ctrl-C` または `--duration 秒数` で終了してください。
インストール後は `micarrayx-online-music` でも受信側を起動できます。

送信WAVは非圧縮PCMの8/16/24/32bitに対応し、周波数・チャンネル順を保持します。
受信の `--sample-width` は1サンプルのバイト数（既定値2 = 16bit）で、送信側と揃えます。
同じケーブルを使用する両端のPCM形式・周波数・チャンネル数を一致させてください。
PortAudioとALSAがそのPCM形式をサポートしている必要があります。

定位には、伝達関数とWAVのチャンネル数・チャンネル順・サンプリング周波数が
一致している必要があります。単一チャンネルの音声を複製しても到来方向の
情報は得られません。サンプルの8チャンネル音声は次の手順で作成できます。

```sh
sh 00init_example.sh  # 伝達関数が未ダウンロードの場合
sh 01run_sim_example.sh
```

## 一括実行例

```sh
sh 06run_online_music_exaple.sh
# TFとWAVを指定し、MUSICパラメータを変更する例
sh 06run_online_music_exaple.sh sample/tamago_rectf.zip sample/jinsei_recons.wav \
    --music-win-size 20 --music-step 10 --thresh 33 --spectrum
```

このスクリプトは一時的なALSA設定を生成し、受信開始を確認してからWAVを一度送信します。
送信終了をファイルで通知し、受信済みのキューを処理してから終了します。
送信プロセスの起動時間にかかわらず録音を続け、`temp/online_music.jsonl` に結果を保存します。
`--duration` を指定した場合は、その録音時間でも終了できます。
サブプロセスと一時設定は終了時に片付けます。
環境変数 `PYTHON`、`LOOPBACK_CARD`、`LOOPBACK_SUBDEVICE`、`ONLINE_OUTPUT` で
Python実行ファイル・カードID・サブデバイス・保存先を変更できます。

## Pythonライブラリ

```python
from hark_tf.read_mat import read_hark_tf
from micarrayx.online import OnlineMUSIC, PyAudioCapture

localizer = OnlineMUSIC(
    read_hark_tf("sample/tamago_rectf.zip"),
    src_num=1, music_win_size=50, music_step=10, threshold=33,
)
with PyAudioCapture(
    "micarrayx_capture", channels=localizer.channels,
    sample_rate=localizer.sample_rate, sample_width=2, chunk_size=1024,
) as capture:
    for samples in capture:
        for result in localizer.process(samples):
            print(result.to_dict())
```

`OnlineMUSIC.process()` は `(channel, sample)` 配列を受け取り、定位結果のリストを返します。
音声ブロック長は任意です。`PyAudioCapture` はPCMを正規化した浮動小数配列を返します。
デバイスなしで、NumPy配列を順番に `process()` へ渡す使い方もできます。
`reset()` は内部状態と時刻の起点をリセットします。
`PyAudioCapture.stop()` は入力だけを停止し、反復処理は受信済みのキューを最後まで返します。
CLIの `--stop-file` は指定ファイルの出現時にこの停止処理を行います。

STFTの重複部分と直近の相関窓を保持するため、ブロックの分割位置によって結果は変わりません。
FFT長と周波数は既定で伝達関数の `nfft`、`samplingRate` から取得します。
指定値と伝達関数のメタデータが異なる場合はエラーにします。
周波数ビンは既存のオフラインMUSICと同じ
`[ceil(min_freq / df), floor(max_freq / df))` を使用します。

初回結果に必要なサンプル数は `fft_len + (music_win_size - 1) * stft_step`、
以降の更新間隔は `music_step * stft_step / sample_rate` 秒です。
完全なSTFT窓・MUSIC窓だけを処理し、末尾の不足分はゼロ埋めしません。
`music_step` は相関窓より小さくても大きくても指定できます。

## 出力と処理負荷

結果は1窓につき1行のJSON（JSONL）です。標準出力に出すには `--output -` を使用します。

```json
{"sample_start":0,"sample_end":6784,"time_start":0.0,"time_end":0.424,"sample_rate":16000,"sources":[{"direction_id":0,"position":[1.0,0.0,0.0],"azimuth_deg":0.0,"elevation_deg":0.0,"power_db":40.0}]}
```

時刻は録音開始を0としたサンプル時刻で、終了サンプルは区間に含みません。
`sources` は既存のピーク検出を使い、閾値を超えた方向を強い順に最大 `src_num` 件返します。
無音や閾値以下なら空のリストになります。`direction_id` はHARKの方向IDです。
音源の追跡IDではありません。
`--spectrum` を付けると `direction_ids` と、その順序の `power_db` 配列も含めます。

音声コールバックは入力を有限長キューに保存し、定位処理はコールバック外で実行します。
オーバーフローやキュー満杯はエラーとして終了し、欠落した音声を連続信号として扱いません。
処理が追いつかない場合は `--music-step` を増やす、使用周波数範囲を狭める、
`--chunk-size` を増やすなどで調整してください。
`--queue-size` を増やすと一時的な遅延への余裕が増えますが、計算速度自体は変わりません。
既定の最大周波数は8000Hzです。16kHz未満の入力には `--max-freq` をナイキスト周波数以下に指定します。
設定生成後にデバイス名が見つからない場合は、両プロセスの `ALSA_CONFIG_PATH` と
`--list-devices` の結果、カードの使用状況・権限を確認してください。

仕様の参考: [Linux snd-aloop](https://github.com/torvalds/linux/blob/master/sound/drivers/Kconfig)、
[PyAudio公式ドキュメント](https://people.csail.mit.edu/hubert/pyaudio/docs/)。
