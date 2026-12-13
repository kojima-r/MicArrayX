# オンラインMUSIC可視化

仮想マイクを入力とするPythonサーバーと、React/Viteで動作する表示画面です。
方向別MUSICスペクトル、到来方向、直近180窓のスペクトル履歴、チャンネル別入力レベル、
最新の定位結果、定位方向ごとのGSC強調音声波形・RMS・ピークレベルを表示します。
各方向の強調音声を選択し、ブラウザーで再生して確認できます。
サーバーは音声を1回だけ取り込み、複数のブラウザへSSEで配信します。

## 起動

Python側には既存のオンライン処理用環境とPyAudioが必要です。
React側にはNode.js 22.12以降とnpmが必要です。
ALSAのアクセス権などは [virtual_mic/README.md](../virtual_mic/README.md) を参照してください。

リポジトリのルートから、別々のターミナルで起動します。

```sh
# ターミナル1：Pythonサーバー（既定 http://127.0.0.1:8000）
conda activate micarrayx-test
sh 07run_online_music_server.sh
```

```sh
# ターミナル2：React（既定 0.0.0.0:5173、LANから接続可能）
sh visualize/run.sh
```

起動したPCでは `http://127.0.0.1:5173`、LAN内の別PCでは
`http://起動したPCのLAN内IPアドレス:5173` をブラウザで開きます。
IPアドレスは起動したPCで `hostname -I` などで確認できます。
`run.sh` は初回と依存関係変更時に `npm ci` を実行します。
Pythonサーバーは既定で `sample/tamago_rectf.zip` と `micarrayx_capture` を使用し、
`ALSA_CONFIG_PATH` が未設定なら `virtual_mic/asound.conf` を生成して読み込みます。
サーバーだけを起動した状態では、仮想マイクに入力された無音を表示します。

別のターミナルから、既知方向のテストWAVを送信します。

```sh
conda activate micarrayx-test
sh 07play_wav.sh
```

引数なしでは `sample/tamago_rectf.zip` の90°方向に対応するチャンネル間の位相差と振幅差（伝達関数）を使い、
3トーンの合成テスト信号を `temp/online_test.wav` に生成します。
既定では3秒・16bit PCMで、チャンネル数と周波数は伝達関数に合わせます。
生成したWAVを `micarrayx_playback` へループ送信し、`Ctrl-C` で停止します。
サーバーが同じ伝達関数を使用していれば、既定の閾値50dBで90°の検出を確認できます。

```sh
# 既存の多チャンネルWAVをそのままループ送信
sh 07play_wav.sh sample/jinsei.wav

# 一度だけ送信（WAVを省略するとテスト信号を生成）
sh 07play_wav.sh --once

# 合成テスト信号の方位・長さ・伝達関数を変更
TEST_DIRECTION=0 TEST_DURATION=5 TF_FILE=sample/tamago_rectf.zip sh 07play_wav.sh
```

`--device`、`--chunk-size` などの送信オプションも指定できます。
`PYTHON`、`ALSA_CONFIG_PATH`、`LOOPBACK_CARD`、`LOOPBACK_SUBDEVICE` は
サーバーの起動スクリプトと同様に指定します。
既存WAVを指定した場合は位相差の合成を行わず、そのファイルをそのまま送信します。
定位の有無・角度は入力音声と伝達関数、閾値に依存します。

### 2方向の音源を同時に検出するテスト

サーバーを2音源設定で起動し、別のターミナルから異なる2つの音声を方向別に割り当てた混合WAVを送信します。

```sh
# ターミナル1：既存のPythonサーバーがある場合は終了してから起動
sh 07run_online_music_server.sh --music-src-num 2

# ターミナル2：React
sh visualize/run.sh

# ターミナル3：0°と90°を同時に仮想マイクへ送信
sh 07play_wav2.sh
```

既定では、内容と声が異なる2つの英語音声を使用します。
`virtual_mic/samples/speaker1.wav` を0°、`speaker2.wav` を90°に割り当て、
`temp/online_test2.wav` に8秒の8チャンネルWAVを生成してループ送信します。
それぞれのWAVを独立して繰り返し、RMSを揃えてから、方向ごとの伝達関数（位相と振幅）を適用して重ねます。
同梱WAVを使用するため、音声合成ソフトの追加インストールや音声ダウンロードは不要です。
Reactでは検出音源数が2となり、0°と90°のスペクトルピーク、到来方向マーカー、定位結果2行を確認できます。
「定位方向の強調信号」に、0°と90°それぞれを強調したモノラル音声の波形とレベルが表示されます。
画面上部の「推定方位」は、その窓で最も強い1音源の方位を表示します。

```sh
# 一度だけ送信
sh 07play_wav2.sh --once

# 手元の異なる音声を使う（WAV1を第1方向、WAV2を第2方向へ）
sh 07play_wav2.sh first.wav second.wav

# 環境変数で入力を指定することも可能
TEST_WAV1=first.wav TEST_WAV2=second.wav sh 07play_wav2.sh --once

# 方位と長さを変更（伝達関数内の異なる方向候補を指定）
TEST_DIRECTIONS=-45,45 TEST_DURATION=10 sh 07play_wav2.sh

# 多チャンネルの入力WAVから使うチャンネルを指定（0から数える）
TEST_CHANNELS=0,1 sh 07play_wav2.sh first.wav second.wav
```

伝達関数は `TF_FILE`、送信デバイス等は `07play_wav.sh` と同じ環境変数・オプションで変更できます。
生成するチャンネル数は伝達関数に従います。2音源のMUSIC処理には3チャンネル以上が必要です。
サーバーの既定値は1音源なので、このテストでは必ず `--music-src-num 2` を指定してください。
入力WAVは既定で各ファイルのチャンネル0を使い、サンプルレートを伝達関数に合わせて変換します。
空・無音のWAVはエラーとし、出力を入力WAVへ上書きする指定も拒否します。
音声の空間化処理は `virtual_mic/mix_wav_sources.py` にあり、
伝達関数の位相とチャンネル間の振幅差を持つFIRフィルターを使うテスト用の合成です（方向ごとに全体の大きさはそろえます）。
部屋の反響や距離による減衰の再現は行いません。同梱音声の内容と生成方法は
[音声サンプルの説明](../virtual_mic/samples/README.md) にあります。
手元の音声では、発話の有無や信号内容によって検出音源数が変わります。

### 2つの音源が少しずつ移動するテスト

固定方向版と同じ2つの音声を使い、開始方向からゆっくり移動して戻るWAVを生成します。
サーバー・Reactを起動した状態で、送信側を次に切り替えてください。

```sh
# ターミナル1
sh 07run_online_music_server.sh --music-src-num 2

# ターミナル2
sh visualize/run.sh

# ターミナル3：既定では24秒の往復をループ再生
sh 07play_wav2_move.sh
```

| 音声 | 既定の移動経路 |
| --- | --- |
| `speaker1.wav` | 0° → 30° → 0° |
| `speaker2.wav` | 90° → 120° → 90° |

2音源の方位差は90°を保ちます。往復はコサイン曲線で、出発・折り返し・帰着時にゆっくり動きます。
実際の合成は伝達関数の方向候補へ丸めます。同梱TFは約5°刻みです。
方向を切り替える際は80msのクロスフェードを入れ、同じ音声を途中から続けて処理します。
音声ファイルを方向ごとに先頭から再生し直すことはありません。
一周期は開始方向へ戻るため、ループ境界でも方位が大きく飛びません。

```sh
# 一往復だけ送信
sh 07play_wav2_move.sh --once

# 手元のWAVを2つ指定
sh 07play_wav2_move.sh first.wav second.wav --once

# 開始方位と移動幅を変更：-30°→-10°→-30°、60°→40°→60°
TEST_DIRECTIONS=-30,60 MOVE_RANGES=20,-20 sh 07play_wav2_move.sh

# 一往復を48秒にして、移動を遅くする
TEST_DURATION=48 sh 07play_wav2_move.sh
```

| 環境変数 | 既定値 | 内容 |
| --- | --- | --- |
| `TEST_DIRECTIONS` | `0,90` | 2音源の開始方位 / 度 |
| `MOVE_RANGES` | `30,30` | 開始方位からの符号付き移動幅 / 度 |
| `TEST_DURATION` | `24` | WAVの長さ＝一往復の周期 / 秒 |
| `MOVE_TRANSITION` | `0.08` | 伝達関数を切り替える際のクロスフェード / 秒 |
| `TEST_WAV1`、`TEST_WAV2` | 同梱の各音声 | 入力WAV。引数での指定が優先 |
| `TEST_CHANNELS` | `0,0` | 入力WAVから使うチャンネル |

`TF_FILE`、`PYTHON`、`ALSA_CONFIG_PATH`、送信デバイス指定などは固定方向版と共通です。
出力は `temp/online_test2_move.wav`、方向ID・方位角・切り替えサンプル位置は
`temp/online_test2_move.json` に保存します。JSON内の時刻はWAVの先頭からの相対時刻です。
Reactの録音開始時刻とは、WAVの送信開始までの時間分だけずれます。

Reactでは、定位結果と方向マーカーが徐々に変わり、スペクトル履歴にも移動の軌跡が現れます。
既定の `max_diff_deg=10`、`min_interval_seconds=1` で、同じ音源IDのカードが方向を変えながら続くことを確認できます。
カードの再生ボタンで、移動中の音源をGSCが追従しているか聴けます。
発話の切れ目や切り替え途中の窓では一時的に未検出になる場合があり、設定欄から無音保持時間などを調整できます。
移動幅に対して伝達関数の方向刻みが粗く、方位を一度も変えられない場合は生成時にエラーにします。
カスタム経路が同じ方向へ重なる場合、2音源を分離して定位できなくなるため、既定の経路での確認を推奨します。

WAVのチャンネル数・チャンネル順・周波数が伝達関数と一致し、PCM幅がサーバーの
`--sample-width` と一致している必要があります。チャンネル情報は
`python -c 'import wave; print(wave.open("sample/jinsei.wav").getparams())'` で確認できます。
単一チャンネルWAVの場合は、先に `01run_sim_example.sh` で多チャンネル音声を生成し、
生成先の `sample/jinsei_recons.wav` を送信してください。
`06run_online_music_exaple.sh` は独立した受信処理も起動するため、同じケーブルを使う
サーバーとの同時実行を避け、送信専用の `play_wav.py` を使用します。

グループ追加前から起動しているターミナルでは、再ログインするか次のように実行します。

```sh
sg audio -c 'PYTHON=/home/kojima/miniconda3/envs/micarrayx-test/bin/python sh 07run_online_music_server.sh'
```

上のPythonパスは使用環境に合わせて変更してください。
Pythonサーバー・React・WAV送信は、それぞれ `Ctrl-C` で終了します。

## 接続先と処理設定

```sh
# 伝達関数・ポート・更新間隔・閾値を変更する例
sh 07run_online_music_server.sh sample/tamago_rectf.zip \
    --port 8001 --music-win-size 50 --music-step 25 --thresh 50

# Reactから接続するPythonサーバーを変更
MICARRAYX_API_TARGET=http://127.0.0.1:8001 sh visualize/run.sh

# Reactの待受ポートを変更（LANから接続可能）
sh visualize/run.sh --port 5174

# 起動したPCからだけ接続できるようにする場合
sh visualize/run.sh --host 127.0.0.1
```

Reactは既定で同じホストの `/api/events` に接続し、ViteがPythonサーバーへ転送します。
画面の「配信サーバー」を空欄にするとこの設定を使います。
LAN内の別PCから利用する場合も空欄のままで接続できます。
PythonサーバーはViteが動作するPCの `127.0.0.1:8000` で待ち受け、Vite経由で配信します。
`http://ホスト名:ポート` を入力して「再接続」を押すと、Pythonサーバーへ直接接続できます。
Pythonの待受アドレスは `--host`、Reactの初期接続先は環境変数 `VITE_API_URL` で変更できます。

「表示を一時停止」はブラウザの描画を止め、音声取り込み・定位・配信は続けます。
「表示を再開」で最新の受信フレームから表示を再開します。
「履歴をクリア」は表示中の履歴だけを削除します。
「表示上限」はスペクトルとヒートマップの色・縦軸の上限で、定位閾値を変更しません。
角度表示は上が正面0°、左が90°、右が−90°です。時刻は録音開始からのサンプル時刻です。
入力レベルは結果を配信した入力ブロックのRMS・ピークをdBFSで表示します。

### ブラウザーから処理パラメータを変更する

「入力ゲイン・定位・追跡の設定」の9項目は、入力後250msで自動送信されます。適用ボタンやサーバーの再起動は不要です。
「反映済み」で受け付けを確認できます。不正な値はエラーを表示し、サーバーの設定は変更しません。

| UIのパラメータ名 | 内容・単位 | 範囲 |
| --- | --- | --- |
| `input-gain-db` | マイク入力のソフトウェアゲイン / dB | −40〜40 |
| `min-freq` | MUSICの最低周波数 / Hz（既定500） | 0以上、`max-freq`未満 |
| `max-freq` | MUSICの最高周波数 / Hz（既定2800） | `min-freq`より大きく、サンプルレートの半分以下 |
| `min-deg` / `max-deg` | 定位に使う伝達関数の方位範囲 / 度（既定 −180 / 180） | −180 ≤ `min-deg` < `max-deg` ≤ 180 |
| `music-src-num` | MUSICの想定音源数 | 1〜入力チャンネル数−1の整数 |
| `thresh` | 検出閾値 / dB | 有限の数値 |
| `max_diff_deg` | 音源追跡で対応付ける3次元角度差 / 度 | 0〜180 |
| `min_interval_seconds` | 同じ音源IDを保持する未検出区間 / 秒 | 0以上 |

入力ゲインは受信したPCMを定位・強調・文字起こしの前に何倍にするかを指定し、
チャンネル別入力レベルにも反映されます。±1（0 dBFS）を超えた値はADCと同様に飽和させ、`CLIP` と表示します。
既定の固有値重み（`--music-eigenvalue-weight unnormalized`）ではMUSICパワーが入力レベルに比例するため、ゲインを上げると（例えば+20 dBで約+20 dB）適切な `thresh` も上がります。`normalized` / `none` ではゲインによって `thresh` を調整する必要はありません。
強調音声の音量と、文字起こしのエネルギー判定（`--transcription-threshold-db`）はゲインの影響を受けます。
起動時の値はサーバーの `--input-gain-db`（既定0）で指定します。

方位範囲を指定すると、その範囲（両端を含む）の伝達関数だけでMUSICスペクトルを計算し、
範囲外の方向は `power_db` が `null` になります（画面では暗く表示）。全周でない範囲では
−180°と180°の端をつながずにピークを探します。使用中の方向IDは `/api/config` の `active_direction_ids` です。
範囲外の音源の強さは判定できないため、範囲外に大きな音源があると、範囲内の弱いピーク
（反射やピークの裾）が閾値を超えて検出されることがあります。

周波数範囲には1つ以上のFFTビンが必要です。実際に使うビン範囲は画面下部に表示します。
入力欄は要求した周波数を保持し、画面下部の値はFFTビンに合わせて丸めた値です。
設定は同じPythonサーバーへ接続しているすべての画面で共有され、他の画面の変更も同期されます。
送信中に続けて入力した場合は、新しい値を保持し、順番に送信します。

サーバーは入力ブロック間で9項目をまとめて切り替え、次の完全なSTFTフレームで定位を更新します。
MUSICの学習窓が未完成なら、完成した時点から反映します。
周波数変更時も全周波数のSTFT履歴・録音時刻を保持し、GSCや音源IDを一律にリセットしません。
音源数を減らした場合なども、保持中のトラックは新しい追跡条件で失効するまで継続します。
表示を一時停止している場合も処理には反映し、描画は「表示を再開」で最新結果へ更新します。
履歴は各時点の設定で計算した結果として残ります。

設定はサーバーの動作中に保持し、再起動時は起動引数の設定に戻ります。

### 音源IDを追跡する

`LocalizationResult` を `SourceTracker` で処理した `TrackerResult` を配信します。
角度差が `max_diff` 以下で、未検出区間が `min_interval` 秒以内なら同じ `source_id` を維持します。
角度差は方位角・仰角を含む3次元の最短角度差です。既定は10°・1秒で、閾値と等しい場合も保持します。
ここでの無音は定位結果での未検出です。サンプル時刻で区間を判定し、ネットワークの遅延には依存しません。

```sh
sh 07run_online_music_server.sh --music-src-num 2 \
    --tracker-max-diff 10 --tracker-min-interval 1.0
```

`--max-diff`・`--min-interval` も同じオプションの別名です。
最新の定位結果には音源IDと方向IDを表示します。強調信号のカードは音源IDごとに維持し、
未検出区間では「再検出待ち」を表示します。IDが失効した後の再検出には新しいIDを付けます。
区間の計算とPython APIは [online/README.md](../micarrayx/online/README.md) を参照してください。

### 定位方向を追従するGSC

GSCは既定で有効です。MUSICで検出した各方向IDに対応する伝達関数を使い、
音源IDごとに独立した `OnlineGSC` でモノラル音声を逐次生成します。
GSCは `LocalizationResult` や検出音源のリストではなく、`TrackerResult` を受け取ります。
同じ `source_id` であれば、短い未検出区間をまたいでも同じGSC処理器と `audio_stream_id` を維持します。
方向IDが変わる場合もSTFTの重なり・学習窓・合成途中の出力を維持し、過去のSTFT窓から新しい方向の係数を計算します。
未検出中は最後の方向で処理を続け、IDが失効したときに出力末尾を送って終了します。
現在の検出数より強調信号のカード数が多くなる場合があります。
方位角が同じで仰角が異なる候補も、MUSICが選んだ方向IDで区別します。

```sh
# MV型の固定ビーム、学習窓50フレーム、10フレームごとに係数更新
sh 07run_online_music_server.sh --music-src-num 2 \
    --gsc-mode mv --gsc-win-size 50 --gsc-step 10

# 定位結果・スペクトルだけを配信
sh 07run_online_music_server.sh --no-gsc
```

既定のGSC固定ビームは `ds` です。GSCの計算本体は `micarrayx/filter/gsc.py`、
STFT・音声復元は `micarrayx/online/gsc.py`、方向ごとの状態管理・配信形式への変換は
`micarrayx/online/enhancement.py` にあります。
新しい音源IDが作られた際は、直近の学習窓分の入力を再処理して初期学習を進めます。
この入力履歴は `fft_len + (gsc_win_size - 1) * stft_step` サンプルに制限します。
学習窓が揃う前はDS出力、以降はGSC出力です。検出前の入力履歴も最初の音声パケットに含まれます。

Reactは方向ごとに直近2秒の波形を表示します。縦軸は正規化PCMの±1で、表示ごとの自動拡大は行いません。
RMS・ピークはその方向の最新音声パケットの値です。`CLIP` はPCM変換時の飽和を示します。
表示の一時停止・履歴クリアはこの波形にも適用されます。

### 選択した強調音声をブラウザーで聴く

1. 「定位方向の強調信号」で、聴きたい方向の「この音声を再生」を押します。
2. 別方向の再生ボタンを押すと、その方向の音声へ切り替わります。同時に再生するのは1方向です。
3. 「再生音量」で出力音量を変更できます。既定は80%、0%でミュートします。
4. カード内または操作欄の「再生を停止」で停止します。

再生するのは、選択後に受信したライブの強調音声です。再生ボタンを押すまで音は出ません。
ブラウザーのユーザー操作に応じてWeb Audioの音声出力を開始します。
（参考：[Web Audioの再生開始に関する公式ガイド](https://developer.mozilla.org/en-US/docs/Web/API/Web_Audio_API/Best_practices)）
表示を一時停止した場合も音声再生は続きます。履歴クリアは再生に影響しません。
波形・RMS・ピークは、再生音量による調整前の値を表示します。

選択した音源IDの失効、音声入力エラー、接続切断、再接続時は再生を停止します。
同じIDを保持している方向変更・未検出区間では再生を継続します。
失効後に再び検出された音源は、再生ボタンを押して選び直してください。
再生中の短い欠落は無音とし、遅延が大きい場合は古い予約音声を破棄して最新側へ戻します。
検出開始時の長い入力履歴は末尾250msまでを使い、再生予約は最大500ms先までに制限します。
通信・音声処理の時間に加え、通常約120msの再生待ち時間が入ります。
LAN経由も従来どおりViteの同じURLから利用できます。

再生処理は `src/pcmPlayer.js` と `src/useAudioPlayback.js` にあります。
PCM16LEを受信時のサンプルレートでWeb Audioのバッファへ変換し、サンプル位置に沿って再生します。
選択していない方向のPCMは復号せず、再生用PCMをReactの履歴へ保持しません。

## 配信API

Python側のHTTP処理は標準ライブラリを使用し、追加のWebフレームワークは不要です。
モジュールからは `python -m micarrayx.online.server TF_FILE [オプション]` で起動できます。
再インストール後は `micarrayx-online-music-server` コマンドも利用できます。

| エンドポイント | 内容 |
| --- | --- |
| `GET /api/config` | 現在の設定、`parameters`、`config_revision`、方向IDと角度の対応 |
| `PATCH /api/config` | 下記6項目の一部または全部をJSONで変更し、反映後の設定を返す |
| `GET /api/status` | 入力状態、エラー、最新のシーケンス番号、接続数 |
| `GET /api/events` | `config`・`status`・`frame`・`audio` イベントを送るSSE接続 |
| `GET /health` | 稼働状態のJSON。音声入力エラー時はHTTP 503 |

プロトコルはバージョン3です。接続時には設定・状態・最新フレームと、保持中の音源IDごとの最新音声パケットを配信します。
以降は定位窓ごとに次の形式の
`frame` イベントを配信し、入力状態の変化は `status` で通知します。

```json
{
  "stream_id": "サーバー起動ごとのID",
  "sequence": 1,
  "config_revision": 0,
  "published_at": 1796300000.0,
  "processing_ms": 18.5,
  "gsc_processing_ms": 4.2,
  "enhanced_sources": [{"source_id": 0, "direction_id": 18, "detected": true, "audio_stream_id": "音源IDごとの音声ストリームID", "azimuth_deg": 90, "elevation_deg": 0, "position": [0, 1, 0], "mode": "ds", "latency_samples": 384}],
  "levels": [{"channel": 0, "rms_dbfs": -28.4, "peak_dbfs": -12.2, "clipping": false}],
  "result": {
    "sample_start": 0, "sample_end": 6784,
    "time_start": 0.0, "time_end": 0.424, "sample_rate": 16000,
    "sources": [{"source_id": 0, "direction_id": 18, "position": [0, 1, 0], "azimuth_deg": 90, "elevation_deg": 0, "power_db": 62}],
    "tracks": [{"source_id": 0, "direction_id": 18, "position": [0, 1, 0], "azimuth_deg": 90, "elevation_deg": 0, "power_db": 62, "detected": true, "last_seen_sample": 6784, "silence_seconds": 0}],
    "expired_source_ids": [],
    "direction_ids": [0, 18], "power_db": [12, 62]
  }
}
```

`levels` は全入力チャンネル分、`direction_ids` と `power_db` は伝達関数の全方向候補分を送ります。
上のJSONは配列を省略した形式例です。音源が検出されなければ `sources` は空です。
`tracks` は未検出中を含めた保持中の音源です。`enhanced_sources` とGSCはこの一覧を使用します。
MUSICスペクトルは周波数方向に集約した既存処理と同じ `10 * log10(power + 1)` です。
`processing_ms` は入力ブロックのMUSIC処理時間を、そのブロックで得た結果数で割った値です。
`gsc_processing_ms` は、その定位時刻までのGSC処理・方向切り替え・パケット生成にかかった時間です。
同じ入力ブロック内で最後の定位時刻より後にあるサンプルの処理時間は含みません。

設定変更APIの例です。JSONのキーは下記のアンダースコア表記を使います。
`min-freq`・`max-freq`・`music-src-num` のハイフン表記も受け付けます。

```sh
curl -X PATCH http://127.0.0.1:8000/api/config \
    -H 'Content-Type: application/json' \
    --data '{"input_gain_db":6,"min_freq":1000,"max_freq":2000,"music_src_num":2,"thresh":50,"max_diff_deg":7.5,"min_interval_seconds":1.0}'
```

指定していない項目は現在の値を使います。全項目を検証してからまとめて反映し、
不正な値・未知のキー・空のパッチはHTTP 400と`{"error":"理由"}`を返します。
JSON以外はHTTP 415、16KiBを超えるリクエストはHTTP 413です。
正しい変更はHTTP 200で設定全体を返し、SSEの`config`イベントでも全接続へ通知します。
`config.parameters`には上記6項目の現在値、`config.config_revision`には変更ごとに増える番号が入ります。
同じ値を指定した場合は番号を増やしません。`frame`と`audio`にも`config_revision`を付けます。
Reactは古い設定のフレームを採用せず、設定通知を取り逃した場合はHTTPから現在値を再取得します。

強調信号は定位の更新間隔とは独立して、GSC出力が得られる入力ブロックごとに `audio` イベントで送ります。

```json
{
  "stream_id": "サーバー起動ごとのID",
  "audio_stream_id": "音源IDごとの音声ストリームID",
  "source_id": 0, "detected": true,
  "direction_id": 18, "azimuth_deg": 90, "elevation_deg": 0, "position": [0, 1, 0],
  "sequence": 1, "sample_rate": 16000,
  "sample_start": 0, "sample_end": 6400, "sample_count": 6400,
  "encoding": "pcm_s16le", "channels": 1, "pcm_base64": "...",
  "waveform": {"min": [-0.1, -0.2], "max": [0.12, 0.18]},
  "rms_dbfs": -24.2, "peak_dbfs": -12.4, "clipping": false,
  "mode": "ds", "filter_updates": 1, "warming_up": false, "ended": false
}
```

配列とPCMを省略した形式例です。`pcm_base64` をBase64復号すると、
リトルエンディアンの符号付き16bit・モノラルPCM音声を取得できます。
`sample_start` は包含、`sample_end` は排他的で、定位結果と同じ録音開始からのサンプル時刻です。
STFTの出力遅延は `fft_len - stft_step` サンプル以上あり、ブロック待ち・定位・通信の時間も加わります。
`waveform.min/max` は、このPCMを等間隔に最大128区間へ分割した各区間の最小・最大値です。
RMS・ピークも送信PCMから計算します。`ended: true` はその方向の最終パケットです。
同じ `audio_stream_id` の音声だけをサンプル位置順に連結してください。
GSCの初期化時は入力履歴から始まるため、異なる音源IDの音声には重複する時刻があり得ます。
同じIDの音声は、方向変更・短い未検出区間をまたいで連続します。

ブラウザは自動再接続します。履歴は各ブラウザのメモリ内に最大180窓だけ保持します。
波形履歴は方向ごとに最大2秒・128パケットです。ReactはPCMを履歴に保持せず、波形用の配列を使います。
サーバーは音声入力とブラウザごとの送信キューを分け、遅いブラウザには古いイベントを省略します。
定位の省略は画面下部、音声の欠落は方向ごとのカードにシーケンス番号の差から表示します。
音声の欠落区間は波形上で空白となり、過去パケットの再送は行いません。欠落のない録音用にはローカルのGSC保存スクリプトを使用してください。
キューの既定値はブラウザごとに32イベントで、`--client-queue-size` で変更できます。
音声入力のオーバーフロー・処理キュー満杯などはサーバーの入力をエラー状態にし、画面にも通知します。
入力エラーを解消した後はPythonサーバーを再起動してください。

## 音源ごとのテキスト化

Python側で`python -m pip install -e '.[online,transcription]'`を実行し、
`OPENAI_API_KEY`を設定したシェルから`07run_online_music_server.sh`を起動してください。
Reactを起動し、各音源の「テキスト化」を有効にすると、その音源の強調音を
`gpt-live-transcribe`へ送り、途中結果と確定結果をカードに表示します。
2音源を同時に有効にしても結果は音源IDごとに分けます。キーをブラウザーへ入力する必要はありません。

初期状態はOFFです。方向が動いても同じ音源IDの書き起こしは続きます。
IDが終了すると送信を終え、結果を「検知完了した音源」に残します。
チェックを外すと新しい音声の送信を止め、送信済みの最後の発話だけ確定を待ちます。
API接続エラーは各カードに表示し、定位と音声再生は継続します。
設定はサーバー単位で共有し、画面を閉じたり表示を一時停止しても送信は続きます。
送信を止めるにはチェックを外してください。

サーバーの追加オプション・API形式・履歴上限は
[onlineのREADME](../micarrayx/online/README.md#強調音声のリアルタイム書き起こし)を参照してください。

## 検知完了した音源

追跡IDが失効した音源、および入力終了時に保持していた音源について、
平均パワー（MUSIC）、トラッキング開始時の方向、終了時の方向、平均方向と書き起こしを表示します。
テキスト化を有効にしなかった音源も表示し、書き起こしがなければ「書き起こしなし」と示します。
確定テキストが後から届いた場合も同じ音源欄を更新します。

統計はPythonサーバーが追跡IDごとに全検出窓を集計します。
平均パワーはMUSICパワーを線形値で平均してdBへ戻した値で、強調音のRMSとは別の指標です。
方向は方位角・仰角で表示し、開始/終了には最初/最後に検出した窓の方向を使います。
平均方向は3次元の単位ベクトルを等重みで平均します。±180°をまたいでも0°にはなりません。
反対方向が相殺して平均を決められない場合は「算出不可」と表示します。
再検出待ちの窓はパワー・方向の平均に加えません。

サーバーは直近20音源の統計を保持します。画面の一時停止・通知欠落・再接続でも平均は変わりません。
サーバー再起動時は履歴をリセットします。書き起こし履歴は従来のセッション保持上限に従います。
Python側にも変更があるため、MUSICサーバーを再起動してから利用してください。

## 検証

```sh
# リポジトリのルートでサーバーのHTTP/SSEテスト
python -m pytest -q tests/test_online_server.py tests/test_online_parameters.py tests/test_online_enhancement.py tests/test_online_tracker.py tests/test_online_transcription.py

# PCM再生処理の単体テスト・ブラウザテストとReactのビルド
cd visualize
npm ci
npx playwright install chromium
npm test
npm run build
```

ブラウザテストは専用のSSEフィクスチャを使用し、表示、一時停止・再開、履歴クリア、再接続、
入力エラー通知、モバイル幅のレイアウト、2方向の強調信号波形・レベル、検出方向消失時の表示切り替えを確認します。
再生テストはPCMの復号・連続性・キュー上限を検証し、ブラウザーテストでは実際のWeb Audio出力を解析して
方向切り替え、音量・ミュート、表示一時停止中の再生、停止、検出終了・再接続時の停止を確認します。
音源IDを保持した方向変更・未検出区間をまたいでも、同じカードと再生が維持されることも確認します。
設定の自動反映、複数画面への同期、連続入力時の順序、不正入力、通信エラー後の再編集、
設定通知の欠落後の再同期もブラウザーテストで検証します。
書き起こしは模擬APIを使って2音源の途中/確定表示、有効化・無効化、移動中の維持、
複数画面への同期、再接続・通知欠落からの復元、キー未設定・APIエラー時の表示を検証します。
