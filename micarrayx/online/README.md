# 逐次定位・音源追跡・GSC

`OnlineMUSIC.process()` が返す `LocalizationResult` を `SourceTracker.process()` に渡すと、
音源ごとに `source_id` を付けた `TrackerResult` を取得できます。

```python
from hark_tf.read_mat import read_hark_tf
from micarrayx.online import OnlineMUSIC, SourceTracker
from micarrayx.online.enhancement import DirectionalGSCBank

tf = read_hark_tf("sample/tamago_rectf.zip")
music = OnlineMUSIC(tf, src_num=2, threshold=50)
tracker = SourceTracker(max_diff=10, min_interval=1.0)
gsc = DirectionalGSCBank(tf, max_sources=2,
                         sample_rate=music.sample_rate, fft_len=music.fft_len,
                         stft_step=music.stft_step)

# block は正規化された (channel, sample) の連続する入力データ。
# 1ブロックに複数の定位時刻がある場合も、その時刻までGSCを進める。
def process(block):
    start = gsc.input_samples
    offset = 0
    for localization in music.process(block):
        end = localization.sample_end - start
        audio = gsc.feed(block[:, offset:end])
        tracked = tracker.process(localization)
        ended, initial = gsc.set_targets(tracked)
        yield tracked, audio + ended + initial
        offset = end
    # 定位結果が出ないブロックにも音声の入出力がある。
    audio = gsc.feed(block[:, offset:])
    if audio:
        yield None, audio
```

入力終了時は `gsc.flush()` の音声も処理してください。
新しい録音を始める場合は各処理器を作り直すか、MUSICとトラッカーを `reset()` し、GSCバンクを作り直します。

## 追跡条件

- `max_diff`：対応付けできる角度差の上限。単位は度、既定値は10°です。
  方位角・仰角から求める3次元の最短角度差を使い、±180°の境界も扱います。
- `min_interval`：同じIDを保持する未検出区間の上限。単位は秒、既定値は1秒です。
  閾値と等しい場合も保持し、超えた場合は新しいIDになります。
- 複数音源は、角度条件内で対応できる数を最大化し、角度差の合計が最小になる1対1の割り当てを行います。
- IDは録音ごとに0から増加し、失効したIDは `reset()` まで再利用しません。

ここでの無音は `LocalizationResult.sources` から音源が検出されない状態です。
音声波形のRMSに基づくVAD判定ではありません。
定位窓を検出区間 `[sample_start, sample_end)` として扱い、
再検出時の空白は `max(0, 新しいsample_start - 最後に検出したsample_end)` で計算します。
未検出のままでは、現在の `sample_end` が最後の検出終端から `min_interval` 秒を超えた時点で失効します。
時刻にはサンプル数を使い、処理速度や通信遅延には依存しません。

## TrackerResult

`TrackerResult` は `LocalizationResult` を継承し、元のサンプル時刻・スペクトルを保持します。

| フィールド | 内容 |
| --- | --- |
| `sources` | 今回検出した音源。元の方向情報に `source_id` を追加 |
| `tracks` | 保持中の全音源。未検出中も最後の方向を保持 |
| `tracks[].detected` | 今回の窓で検出された場合は `True` |
| `tracks[].last_seen_sample` | 最後に検出した窓の排他的な終端 |
| `tracks[].silence_seconds` | 最後の検出終端からの未検出時間。検出中は0 |
| `expired_source_ids` | 今回失効したID |

`to_dict(include_spectrum=True)` でJSON向けの辞書へ変換できます。
`SourceTracker` はサンプル時刻が増加する順に、同じサンプルレートで結果を受け取る必要があります。

## GSCとの接続

`DirectionalGSCBank.set_targets()` は `TrackerResult` を受け取り、`tracks` の `source_id` ごとに
独立した `OnlineGSC` と `audio_stream_id` を保持します。単なる音源のリストは受け付けません。
定位結果の `sample_end` まで `feed()` で入力を進めてから渡してください。
`max_sources` は同時検出数の上限で、未検出中に保持するトラック数とは区別します。

同じ `source_id` は、短い未検出区間でも同じGSC処理器・音声ストリーム・連番を引き継ぎます。
方向IDが変化した場合は `OnlineGSC.retarget()` により、過去の生STFT窓を使って
新しいステアリング・ブロッキング行列に対する係数を計算します。
STFTの重なり、学習窓、サンプルカウンター、合成途中の出力はリセットしません。
同じ方向IDであれば係数の再初期化も行いません。
アルゴリズム本体は `micarrayx/filter/gsc.py`、逐次状態の管理は `micarrayx/online/` にあります。

未検出区間も最後の方向で入力を処理します。IDが失効したときだけ末尾を送って処理器を破棄します。
したがって、現在の検出数より強調信号の数が多くなる場合があります。
短い未検出の後でも同じ音声ストリームが続き、失効後の再検出には新しいID・ストリームを割り当てます。

## サーバー

```sh
sh 07run_online_music_server.sh --music-src-num 2 \
    --tracker-max-diff 10 --tracker-min-interval 1.0
```

`--max-diff`・`--min-interval` も同じオプションの別名です。
SSEの `frame.result` は `TrackerResult` の辞書、`audio` は `source_id` 付きの強調信号です。
Reactでも音源IDを表示し、ID保持中は方向変更・未検出をまたいで再生を継続します。

## 動作中の設定変更

MUSICのステアリングベクトルは既定で伝達関数の振幅と位相をそのまま使います（`--music-steering amplitude`）。
従来の位相のみ（各マイクの振幅を1に正規化）に戻すには `--music-steering phase` を指定します。
設定値は `/api/config` の `steering` で確認できます。

MUSICのSTFT窓は既定でHARK MultiFFTの既定と同じCONJ窓（複素窓。値は実数）です（`--stft-window conj`）。
従来のハミング窓に戻すには `--stft-window hamming` を指定します。`/api/config` の `window` で確認できます。
GSC（音声強調）のSTFTは従来どおりハミング窓です。

周波数方向の統合は既定でHARK LocalizeMUSICの式(16)と同じく、各周波数ビンを
正規化前の相関行列の最大固有値の平方根 √λ₁ で重みづけします（`--music-eigenvalue-weight unnormalized`）。
このパワーは入力レベルに比例して変わるため、適切な `--thresh` も入力レベルや入力ゲインによって変わります。
`normalized` は重みをビン平均で割り（レベルに依存しない）、`none` は従来の重みなしの平均です。
`/api/config` の `eigenvalue_weight` で確認できます。

`PATCH /api/config`で`input_gain_db`（−40〜40 dB）、`min_deg`・`max_deg`（定位に使う伝達関数の方位範囲、既定 −180〜180）、`min_freq`、`max_freq`、`music_src_num`、`thresh`、
`max_diff_deg`、`min_interval_seconds`を部分更新できます。Reactの設定欄もこのAPIを使います。
検証が完了したパッチだけを入力ブロック間で反映し、次の完全なSTFTフレームで結果を更新します。
設定の世代は`config_revision`で識別し、SSEの`config`イベントで全接続へ通知します。

`OnlineMUSIC.configure(min_freq=..., max_freq=..., src_num=..., threshold=...)`は
全周波数のSTFT履歴とサンプル時刻を保持して設定を変えます。
`request_update()`は、通常のMUSIC更新周期を待たずに次のフレームで結果を要求します。
`SourceTracker.configure(max_diff=..., min_interval=...)`も既存の音源ID・履歴を保持します。
サーバーはこれらとGSCの同時検出数を同じロックの中で更新します。

## 強調音声のリアルタイム書き起こし

送り先はOpenAI Realtimeとローカル ASR（[transcription_server](../../transcription_server/README.md)）を
起動中に切り替えられます（下の「書き起こしの接続先」）。`REALTIME_URL`を書き換える必要はありません。

```sh
python -m pip install -e '.[online,transcription]'
# サーバーを起動するシェルでOPENAI_API_KEYを設定してください。
# キーをReactの環境変数やソースコードへ記入しないでください。
sh 07run_online_music_server.sh --music-src-num 2
```

Reactの各音源カードにある「テキスト化」をチェックすると、その音源のGSC強調信号を
`gpt-live-transcribe`へ逐次送信します。初期状態は全音源でOFFで、OFFの音源は送信しません。
APIキーが未設定、追加依存が未導入、GSC無効の場合はUIに理由を表示します。
キーはPythonプロセスだけで使用し、HTTP/SSEには含めません。

`micarrayx/online/transcription.py`が音源ごとに独立したWebSocket接続とキューを持ち、
モノラルPCM16を状態付きFIRで24 kHzへ変換します。APIの途中結果は随時表示し、
アプリ側のRMS判定で発話終了時に`input_audio_buffer.commit`を送り、確定結果へ置き換えます。
`gpt-live-transcribe`には`server_vad`を設定しません。
無音判定は追跡の未検出判定とは別で、既定値はRMS −45 dBFS未満が0.6秒です。
連続発話も最大12秒で区切り、発話前の200 msを含めます。

```sh
sh 07run_online_music_server.sh --music-src-num 2 \
    --transcription-threshold-db -45 --transcription-silence 0.6 \
    --transcription-max-turn 12
```

**各音源の音声は、既定で「話者のいない区間だけで学習する」GSCの出力です**（`--audio-output gsc --gsc-adapt target-absent`）。
画面の波形・レベル・再生と書き起こしはすべてこの同じ信号を使うので、聞こえている音と書き起こされる音は一致します。
以下は、旧来の常時学習するGSCが話者を消した経緯と、その対策の比較です。
GSCの適応キャンセラーは直近0.4 sの窓（話者の声を含む）で学習し直し、ブロッキング行列は伝達関数の位相しか揃えないため、
振幅差や残響で目的音がノイズ参照へ漏れると話者自身を消すように学習します。TAMAGOの実伝達関数でのシミュレーションでは、
最初の学習以降に話者が`ds`で約45 dB、`mv`で約12 dB下がり、実機でも「今日はいい天気ですね」が冒頭0.5秒の「今日は」だけになりました。
DSビームは適応しないので声を消しません（同条件で −6 dBのまま）。`OnlineGSC.take_beam()`がGSC出力とサンプル単位で揃えて同じSTFTから合成します。
適応を一切しない遅延和ビームに戻すには`--audio-output ds`（旧名`--transcription-beam ds`）を付けます。雑音の抑圧はGSCより弱くなります。
どちらを配信しているかは`config.gsc.output`と各`audio`イベントの`output`に入り、画面の見出しにも表示します。

**`--audio-output gsc`の適応は既定で「話者のいない区間だけ」です**（`--gsc-adapt target-absent`、旧来の動作は`always`）。
各音源のキャンセラーは、その音源が検出されていない区間の音（他の音源や部屋の雑音）だけで学習し、検出中は係数を固定します。
- ある区間を学習に使うのは、その区間と次の定位結果の両方でその方向（±30°、`seed_exclude_deg`）に何も検出されなかったときだけです。定位は発話の始まりに最大1窓遅れるので、検出直前の区間には最初の音節が入っていることがあります。
- 判定はIDではなく方向で行います。話者の検出は5°→20°→35°のように跳ね、IDが分かれることもあるためです。
- MUSICが発話の途中で話者を見失うことがあります（シミュレーションでは文の途中で2秒）。そのため、固定ビームの出力が学習済みの雑音より3 dB（`energy_guard_db`）以上大きい区間も「話者あり」として扱います。この区間で学習していたときは、話者が5 dB下がりました。
- 新しい音源は、その方向に何も検出されていなかった直近の区間（他の方向の音源を含む）で学習を済ませた状態で始まります。最初の発話から雑音を抑えられます。

比較は`python -m micarrayx.online.compare_gsc TF.zip SPEECH.wav --scenario quiet|interferer --seed N [--output-dir DIR]`で再現できます。
音声をTAMAGOの伝達関数と残響（初期反射とマイクごとに独立な後部残響）で配置し、サーバーと同じパイプライン（MUSIC→追跡→GSC）に通します。
実際に適用された重みを、話者と雑音に別々にかけて測ります。`--output-dir`を付けると、各方式の出力をWAVで保存します。
実機で書き起こした「今日はいい天気ですね」を、5°方向から2回話した場合の結果です。値は話者・雑音の出力レベル（マイク0比、dB）と、SNRの改善量（dB）です。
条件は quiet（干渉音 −25 dB）と interferer（−100°の連続雑音、−5 dB）の2つで、シード0〜3を回しました。interferer seed 2 は話者が一度も定位されなかったので除き、計7試行の平均（1・2回目の発話の平均）を載せています。

| 方式 | 話者 | 雑音 | SNR改善 | 0.5 s単位の話者の最悪値 |
|---|---|---|---|---|
| 遅延和ビーム（`--audio-output ds`） | −5.0 | −6.7 | +1.8 | −7 |
| GSC ds / always（旧来） | −9.2 | −8.2 | −1.0 | −18 |
| **GSC ds / target-absent** | **−4.2** | **−12.6** | **+8.3** | −9 |
| GSC mv / always | −5.3 | −2.6 | −2.7 | −11 |
| GSC mv / target-absent | +2.3 | −5.8 | +8.1 | −4 |

- `ds / always`は、学習するたびに話者を遅延和ビームより最大13 dB下げます。
- `ds / target-absent`は、雑音を遅延和ビームより3〜10 dB多く下げます。話者は平均で遅延和ビームと同じかそれ以上残ります（試行ごとの差 −0.2〜+2.3 dB）。ただし seed 3 の部屋では、発話後半の0.5 s区間が遅延和ビームより1〜4 dB下がりました。
- `mv / target-absent`のSNR改善は同程度ですが、話者がマイクより最大3.6 dB大きく出ます。伝達関数のずれをMVDRが増幅している状態なので、歪みが心配です。
- どの方式でも、発話の最初の約0.4 sは定位が間に合わず出力されません（interfererで被覆率81%）。

認識言語は`--transcription-language`（既定`ja`、`auto`でモデルの自動判定）で
`session.update`の`transcription.language`として送ります。
`--transcription-gain-db`は書き起こしへ送る音声だけを増幅し（RMS判定の前、飽和はクリップ）、
定位・GSC・画面のレベル表示は変えません。TAMAGOのGSC出力は実測で中央値 −80 dBFS、
ピークでも −46 dBFS程度で、既定の −45 dBFS判定をほとんど越えず発話の一部しか送られなかったため、
`07run_online_music_server_TAMAGO.sh`は既定で+30 dB（`TAMAGO_TRANSCRIPTION_GAIN_DB`）を掛けます。
発話判定にはヒステリシスがあり（`--transcription-hysteresis-db`、既定10 dB）、
閾値を越えて始まった発話は閾値−10 dBを下回るまで続きとみなします。文末が小さくなる日本語で
「今日は」だけ確定して「いい天気ですね」が別の空のターンになる分割を防ぐためです。
TAMAGO用スクリプトは閾値も −55 dBFS（`TAMAGO_TRANSCRIPTION_THRESHOLD_DB`）に下げます。
GSC音声はMUSICが音源を検出している間しか流れないので、閾値を下げても無人の部屋の雑音を送り続けることはありません。

送った発話ごとに次の行をログに出します。

```
transcription turn source=27 sent 2.40s (voiced 1.62s) rms=-47.3dBFS peak=-38.1dBFS end=silence
```

`voiced`は閾値（継続中はヒステリシス分下げた値）を越えたフレームの長さ、`end`は区切った理由
（`silence`/`max_length`/`end`）です。1文が複数行に割れて`voiced`が短いならゲインを上げるか閾値を下げ、
無音でも`voiced`が伸びるならその逆に調整してください。

認識結果がおかしいときは、`--transcription-dump-dir DIR`（TAMAGO用スクリプトでは
`TAMAGO_TRANSCRIPTION_DUMP_DIR=DIR`）で、各ターンに送った音声をそのままWAVに保存できます。
24 kHzモノラル16 bit、ゲイン適用後で、書き起こしモデルが受け取ったものと同じバイト列です。
ファイル名は`20261221-175848_src4_6bf752d6_turn0.wav`のように音源IDとターン番号を含み、
`turnN`はログの`transcript ... order=N`に対応します（保存時にも`transcription dump ... -> パス`を出します）。
書き込みに失敗しても書き起こしは止めず、警告をログに出します。容量の上限はないので、調査が済んだら外してください。

同じ`source_id`と`audio_stream_id`は方向変更・短い未検出区間でも同じ接続を保ちます。
ID失効時には最後の発話を確定し、新しい音源IDの送信はユーザーが有効にするまで開始しません。
終了した音源の書き起こしもReactに残します。停止操作後は未送信キューを破棄し、
既に送った発話の確定結果を最大8秒待ちます。停止時の未送信末尾は書き起こし対象外です。
APIエラー・キュー上限超過・音声の不連続があれば、その音源の送信を停止して理由を表示します。
自動再試行は行わず、再度チェックして再開します。定位・GSC・他音源の送信は継続します。

設定・結果は同じPythonサーバーに接続した全画面で共有します。
表示一時停止やブラウザーを閉じる操作では送信を止めません。チェックを外すかサーバーを停止してください。
音声を送信した分はOpenAI APIの利用対象になります。
同時接続は最大8音源、キューは各音源5秒または256パケット、
表示履歴は最大20セッション・各20発話です。永続保存は行いません。

### 書き起こしのHTTP/SSE

`GET /api/config`の`transcription`に利用可否とモデル名を含めます。
`GET /api/transcription`で現在の状態を取得します。有効化・無効化には以下を送ります。

```http
PATCH /api/transcription
Content-Type: application/json

{"stream_id":"現在のサーバーID","audio_stream_id":"選択した強調音声ID","enabled":true}
```

定位した音源をすべて書き起こす（画面の「入力ゲイン・定位・追跡の設定」にあるスイッチ）には、
`audio_stream_id`/`enabled`の代わりに`auto_all`を送ります。

```http
PATCH /api/transcription
Content-Type: application/json

{"stream_id":"現在のサーバーID","auto_all":true}
```

ONの間は、閾値・探索方位・想定音源数・追跡の条件を満たして新しく定位された音源を
それぞれ1回だけ有効化します（GSCが新しい方向で再生する先頭部分から送るので、話し始めも欠けません）。
同時8音源の上限を超えた音源は有効化せず、サーバーのログに警告を出します。
画面で「テキスト化」を外した音源は再開しません。OFFにすると、この設定で始めた書き起こしだけを止め、
手動で有効にした音源はそのまま続けます。状態はスナップショットの`auto_all`で全画面に共有されます。
起動時からONにするには`--transcribe-all`を付けます。

書き起こしの言語は、起動中にも変えられます（LabChatはEnglish conversationの切り替えに合わせてこれを送ります）。

```http
PATCH /api/transcription
Content-Type: application/json

{"stream_id":"現在のサーバーID","language":"en"}
```

`language`は`ja`・`en`などのISO-639-1コードか、`"auto"`/`null`（自動判定）です。
実行中の全セッションには、開いている接続のまま`session.update`を送り直します。再接続しないので、送信中の音声は途切れません。
その後に始まるセッションにも同じ言語が使われます。設定は全画面で共有で、スナップショットの`language`と`/api/config`の`transcription.language`に反映されます。
起動時の値は`--transcription-language`です。

### 書き起こしの接続先（OpenAI / ローカル ASR）

```http
PATCH /api/transcription
Content-Type: application/json

{"stream_id":"現在のサーバーID","engine":"local","local_backend":"qwen3-asr"}
```

- `engine`：`openai`（OpenAI Realtime）か`local`（ローカル ASR）。
- `local_backend`：ローカル ASR のモデル。`faster-whisper`か`qwen3-asr`。
- `local_host`・`local_port`：ローカル ASR の接続先。このマシンのアドレスならそこでプロセスを起動し直し
  （前のアドレスで起動していたプロセスは停止）、別のマシンならそこで起動済みのサーバーに接続します。
  `openai`使用中に変えた場合は、記録だけして次に`local`へ切り替えたときに使います。
- `restart: true`：設定を変えずに張り直します。`local`ならローカル ASR のプロセスも再起動します。

どれも省略でき、省略した項目は現在の値のままです。
切り替えると、書き起こし中のセッションを閉じ、まだ定位中の音源について新しい接続先で開き直します
（transcribe-all がONなら、その時点の全音源を開き直します）。切り替え中の発話の途中結果は失われます。

`local`にすると、このサーバーが`transcription_server/run.sh --backend B --host H --port P`を起動し、
`/health`がreadyになるまで待ってから接続します。モデルの読み込み（CPUで数十秒、初回はダウンロードも）が
終わるまでは`available: false`、`reason`が「起動中」です。ローカル ASR の出力は`[local-asr]`付きでこのサーバーのログに出ます。
バックエンドを変えるとプロセスを入れ替え、`openai`に戻すと停止します。このサーバーの終了時にも停止します。
同じポートで手動起動済みのサーバーがあれば、バックエンドが一致するときだけそれを使い、停止はしません
（一致しなければ`error`として報告します）。`--local-asr-host`が別のマシンなら起動はせず、そこで動いているサーバーを使います。
ローカル ASR はキー不要です（`TRANSCRIPTION_SERVER_API_KEY`を設定した場合は、このサーバー側にも同じ値を設定）。

起動時の値は`--transcription-engine`（既定`openai`）と`--local-asr-backend`（既定`faster-whisper`）で、
`--local-asr-port`（既定8765）、`--local-asr-host`、`--local-asr-args`（`run.sh`への追加引数。例：`"--device cpu"`）も指定できます。
状態はスナップショットと`/api/config`の`transcription`にある`engine`・`local_backend`・`url`・`model`・`local`
（`state`が`stopped/starting/ready/error`、`managed`、`model`、`error`、`pid`）で分かります。
変わるたびにSSEの`transcription`と`config`イベントを送ります。

成功時の応答とSSEの`transcription`イベントは同じスナップショット形式です。
`language`（現在の書き起こし言語、自動判定ならnull）、`available`・`reason`、上記の接続先の情報を含めます。`sessions[]`には`source_id`、`audio_stream_id`、`session_id`、`enabled`、
`state`（`connecting/streaming/finishing/stopped/error`）、`error`、`utterances`を含めます。
各発話は`item_id`、`order`（commit受付前はnull）、`text`、`final`を持ち、
commitが受け付けられると`duration_seconds`（そのターンで送った音声の長さ。前置きと終わりの無音を含む）と
`voiced_seconds`（エネルギーゲートを超えた時間＝実際に話していた長さ）も加わります。
確定通知の到着順に依存せず対応する発話だけを更新します。
スナップショットの`revision`を`frame.transcription_revision`にも載せ、
Reactは通知欠落時にHTTPから再同期します。接続し直した画面にも現在の結果を送ります。

実装は[OpenAI Realtime transcription](https://developers.openai.com/api/docs/guides/realtime-transcription)に従います。
`tests/test_online_transcription.py`ではローカルの模擬WebSocket APIを使用し、
実APIのキー・課金なしでPCM変換、2音源の分離、途中/確定結果、停止、エラーを検証します。
実APIの認識品質確認には、利用可能なキーを設定したサーバーで実音声を流してください。

## 検知完了した音源の統計

`SourceHistory`（`micarrayx/online/source_history.py`）は`TrackerResult.sources`に含まれる
各音源IDの検出窓を集計し、`expired_source_ids`で終了した音源を履歴へ移します。
サーバー入力の停止・エラー時も保持中の音源を履歴へ移します。
GSCや書き起こしの有効/無効に依存せず、直近20音源を保持します。

平均パワーは各窓の`power_db`に対する`10 log10(mean(10 ** (power_db / 10)))`です。
計算は対数領域で行い、大きいdB値でもオーバーフローしないようにします。
平均方向は各窓の方位角・仰角を3次元の単位ベクトルに変換した等重み平均です。
開始/終了の方向には、最初/最後の検出時の方向を使います。
未検出中にトラッカーが保持する方向・パワーは重複集計しません。

`GET /api/source-history`とSSEの`source_history`は同じスナップショットを返します。

```json
{
  "stream_id": "現在のサーバーID",
  "revision": 1,
  "sources": [{
    "source_id": 0, "audio_stream_id": "強調音声ID",
    "observation_count": 2, "mean_power_db": 57.0329137812,
    "start_direction": {"azimuth_deg": 175, "elevation_deg": 0},
    "end_direction": {"azimuth_deg": -175, "elevation_deg": 0},
    "mean_direction": {"azimuth_deg": 180, "elevation_deg": 0},
    "sample_rate": 16000, "sample_start": 0, "sample_end": 12800,
    "completed_sample_end": 32000, "reason": "expired"
  }]
}
```

`sample_end`は最後の検出窓の終端、`completed_sample_end`は失効を判断した窓の終端です。
`reason`は`expired`、`input_stopped`、`input_error`のいずれかです。
GSC無効時の`audio_stream_id`、パワー未提供時の`mean_power_db`はnullです。
反対方向が相殺して平均を決められない場合の`mean_direction`もnullです。
平均が極方向を向く場合、方位角はnull、仰角は±90°です。
`frame.source_history_revision`に履歴の世代を含め、Reactは通知の欠落時にHTTPで再同期します。
サーバー側で集計するため、ブラウザーに配信しなかった窓も統計へ含まれます。
