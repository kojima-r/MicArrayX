# ローカルのRealtime書き起こし互換サーバー

`micarrayx/online/transcription.py`が使うWebSocketイベントを受け付け、
faster-whisperまたはQwen3-ASRで音源ごとの音声をローカル認識します。
ReactやMUSIC/GSC処理の変更は不要です。OpenAIの音声認識モデルと同じ認識結果・遅延を保証するものではありません。

## インストールと起動

リポジトリのルートで実行します。Python 3.10以降が必要です。
ASR依存は専用の`transcription_server/.venv`へインストールします。

```sh
# NVIDIA GPU用。既存のconda環境を作成元にするなら先にactivateします。
sh transcription_server/setup.sh --gpu
sh transcription_server/run.sh --device cuda --compute-type float16

# CPUで使用する場合
sh transcription_server/setup.sh
sh transcription_server/run.sh --device cpu --compute-type int8
```

`--model`を省略した場合の既定モデルは、実際に使うデバイスで決まります。
GPUでは`turbo`、CPUでは`small`です（`--device auto`でGPUが見えない場合もCPU扱い）。
選んだモデルは起動ログ（`faster-whisper model not specified; using small on cpu`）と`/health`に出ます。
CPUでも別のモデルを使う場合は`--model turbo`などと明示してください。最初の起動でモデルをHugging Faceからダウンロードし、
モデル読み込み・ウォームアップ完了後にポート8765で待ち受けます。
`Local transcription ready:`が表示されてからMUSICサーバーを起動してください。
GPU用起動スクリプトは、pipで導入したcuBLAS/cuDNNの共有ライブラリーの位置を設定します。
Python側の既存音声処理環境にはASRパッケージを追加しません。

```sh
# 日本語に固定する場合。既定のautoは自動言語判定です。
sh transcription_server/run.sh --device cuda --compute-type float16 --language ja

# モデルやGPU番号を変える場合
sh transcription_server/run.sh --model large-v3 --device cuda --device-index 1

# ダウンロード済みモデルだけを使う場合
sh transcription_server/run.sh --device cuda --local-files-only
```

独自のPython環境を使う場合は、`TRANSCRIPTION_PYTHON=/path/to/python`で指定できます。
`PYTHON`も使用できます。`run.sh`へのコマンド引数はすべてPythonサーバーへ渡します。
`--download-root`でキャッシュ先、`--model /path/to/model`でローカルモデルを指定できます。
完全なオフライン起動にはモデルとその関連ファイルをあらかじめ揃え、`--local-files-only`を使用してください。

## Qwen3-ASRを使用する

```sh
sh transcription_server/setup.sh --qwen        # CPU版PyTorch（CUDAなし）
sh transcription_server/setup.sh --qwen --gpu  # CUDA 12.4版PyTorch
sh transcription_server/run.sh --backend qwen3-asr --verbose

# 日本語に固定する場合
sh transcription_server/run.sh --backend qwen3-asr --language ja --verbose

# モデルを明示する場合（省略時はGPUで1.7B、CPUで0.6B）
sh transcription_server/run.sh --backend qwen3-asr --model Qwen/Qwen3-ASR-1.7B
```

`--backend qwen3-asr`を指定すると、専用の`.venv-qwen`を自動選択します。
`--model`を省略した場合の既定モデルは、実際に使うデバイスで決まります。
GPUでは`Qwen/Qwen3-ASR-1.7B`（既定精度bfloat16）、CPUでは`Qwen/Qwen3-ASR-0.6B`（float32）です。
`--device auto`でCUDAが使えない場合もCPU扱いで0.6Bになり、選んだモデルは起動ログに出ます。
CPUでも1.7Bを使いたい場合は`--model Qwen/Qwen3-ASR-1.7B`を明示してください。
`--device-index`でGPU番号、`--compute-type`でfloat16/bfloat16/float32、
`--max-new-tokens`で出力トークン数の上限（既定512）を指定できます。
`--language`は`auto`、`ja`、`en`などのコードと`Japanese`、`English`などの名前を受け付けます。
CPUでは`--device cpu --compute-type float32`を使います。int8はこのバックエンドでは使用しません。

Qwen用の依存はqwen-asr 0.0.6とPyTorch 2.6.0です。`--qwen`だけならCPU版
（`requirements-qwen.txt`、`torch==2.6.0+cpu`、NVIDIAのライブラリは入りません）、
`--qwen --gpu`ならCUDA 12.4版（`requirements-qwen-gpu.txt`）を`.venv-qwen`へ入れます。
同じ`.venv-qwen`に対して切り替えて実行すると、torch類は指定した版へ入れ替わります。
CPU版では`--device auto`が自動的にCPUを選び、精度はfloat32になります。
faster-whisperの環境とは分けてインストールします。
`setup.sh`は、既存の仮想環境のPythonが起動しない場合（別のマシンで作った`.venv*`を
コピーした場合など）、その環境を作り直します。
`PYTHON`または`TRANSCRIPTION_PYTHON`を明示した場合は、そのPythonが優先されます。
初回のモデル取得後は`--local-files-only`でオフライン起動できます。

公式Transformers実装に、現在の音声スナップショットを渡して逐次認識します。
途中結果の安定化・commit・音源ごとの接続管理はfaster-whisperと共通です。
Qwen公式のvLLM用ネイティブストリーミングAPIは使用しません。
クライアントのURL、モデル名の互換用設定、Reactはそのままで切り替えられます。

## 現在のクライアントから接続する

MUSICサーバーから起動するのが簡単です。`REALTIME_URL`の書き換えや、ダミーの`OPENAI_API_KEY`は不要になりました。

```sh
# 起動時からローカル ASR を使う（MUSICサーバーがこのサーバーを起動・停止します）
sh 07run_online_music_server.sh --music-src-num 2 --transcription-engine local --local-asr-backend qwen3-asr
```

起動中の切り替えは`PATCH /api/transcription {"stream_id": …, "engine": "local", "local_backend": "faster-whisper"}`で、
LabChatの接続先パネル（「書き起こし（MicArrayX）」）からも行えます。
詳しくは[逐次定位のREADME](../micarrayx/online/README.md)の「書き起こしの接続先」を参照してください。
このサーバーを手動で起動しておいた場合は、バックエンドが一致すればそれをそのまま使います。

別のターミナルで`sh visualize/run.sh`と`sh 07play_wav2.sh`を起動し、
Reactの音源カードで「テキスト化」を有効にします。
`MODEL = "gpt-live-transcribe"`はそのまま使用します。
ローカルサーバーがこのモデル名を互換用の名前として受け付け、実際には`--model`で選んだモデルを使います。

書き起こしの言語は接続ごとに`session.update`の`transcription.language`で指定でき、
同じ接続のまま`session.update`を送り直すと言語だけ変更できます（OpenAIと同じ動作。他の設定の変更は新しい接続が必要です）。
指定しなければ`--language`の値を使います。faster-whisperはWhisperの言語コード、Qwen3-ASRはコードか言語名を受け付け、
対応しない言語は`invalid_language`エラーになります。

既定の待受は`127.0.0.1`です。ASRを別PCへ置く場合は、そのPCで`--host 0.0.0.0`を付けて起動し、
MUSICサーバーに`--local-asr-host <ASRのPCのIP>`を指定してください（別PCのサーバーは起動・停止しません）。
ReactのブラウザーはASRへ直接接続せず、従来どおりMUSICサーバーから結果を受信します。
既定ではBearerの値を検証しません。認証を有効にする場合はASR起動環境に
`TRANSCRIPTION_SERVER_API_KEY`を設定し、MUSIC側にも同じ`TRANSCRIPTION_SERVER_API_KEY`を設定します。

## 互換範囲

接続先は`/v1/realtime?intent=transcription`です。1接続を1音源として扱います。
音源IDは現在のクライアントが対応付けます。ASRサーバーへ音源IDを渡す必要はありません。

| 受信イベント | 処理・送信イベント |
| --- | --- |
| `session.update` | `type: transcription`、`audio/pcm`の24 kHzモノラル、`model: gpt-live-transcribe`、`delay: low`、手動commitを検証し、`session.updated`を返す |
| `input_audio_buffer.append` | Base64のPCM16LEを受信。状態付きFIRで16 kHzへ変換し、安定した追加文字列を`conversation.item.input_audio_transcription.delta`で返す |
| `input_audio_buffer.commit` | 現在の発話を分離してすぐに`input_audio_buffer.committed`を返し、認識後に`conversation.item.input_audio_transcription.completed`を返す |

接続時には`session.created`も送信します。
途中・commit受付・確定は同じ`item_id`を使い、次のcommitには`previous_item_id`を付けます。
確定イベントの`transcript`はその発話の全文です。無発話の認識結果が空でも確定を通知します。
不正要求は`error`、発話の推論失敗は`conversation.item.input_audio_transcription.failed`で通知します。
一般のResponses/Chat API、音声応答、WebRTC、クライアントシークレット発行、server VADは実装しません。

## 途中結果・並列処理・上限

モデルはプロセス内で1つを共有し、推論スレッドで1件ずつ処理します。
WebSocket受信は推論待ちで止めません。
確定処理を待機中の途中認識より優先し、同じ接続から古い途中認識要求が蓄積しないようにします。
commitで閉じた発話や切断済み接続の途中結果は送信しません。

現クライアントは途中文字列を追記するため、連続する2回の認識が一致した接頭部分のうち、
まだ送信していない部分だけをdeltaとして送ります。
後からその接頭部分が修正された場合は途中送信を保留し、確定全文で修正します。
同じ音声だけで途中認識を繰り返すことはしません。
初期値は1秒以上の音声から、0.5秒間隔で途中認識を要求します。
0.5秒は要求間隔であり、表示遅延の保証ではありません。

| オプション | 既定値 | 内容 |
| --- | --- | --- |
| `--partial-interval` | 0.5秒 | 途中認識の要求間隔 |
| `--min-partial-seconds` | 1秒 | 途中認識を始める最小音声長 |
| `--max-connections` | 8 | 同時接続数の上限 |
| `--queue-size` | 32 | 待機中の推論要求数の上限 |
| `--max-buffer-seconds` | 64秒 | 1接続で保持する未確定音声の合計上限 |
| `--max-pending-turns` | 4 | 1接続で確定を待てる発話数 |

1回のappendは最大2秒、commitは最小100 msです。
上限に達した場合はエラーを返し、音声を黙って間引きません。途中認識要求は負荷に応じて省略できます。
通常は書き起こし内容をサーバーログへ記録しません。
`--verbose`では音声長、キュー待ち時間、推論時間に加え、
送信した途中結果の累積テキストと確定全文をセッションID・発話ID付きで記録します。
テキストは日本語を保ったJSON文字列として出力し、改行などはエスケープします。
生の音声データと認証ヘッダーは`--verbose`でも記録しません。
`GET /health`で準備状態・バックエンド名・現在の接続数を確認できます。
音声の保存機能はありません。書き起こし結果は通常メモリー内に保持し、
`--verbose`の場合はログ出力先にも記録します。

現クライアントは停止後の確定を最大8秒待ちます。
モデル・音声長・接続数によって待ち時間は変わるため、多音源で遅延が増える場合は
小さいモデル、同時接続数、クライアントの`--transcription-max-turn`を調整してください。

## WAVによる実認識の確認

モノラルPCM16のWAVを指定します。複数指定した場合は独立した接続で同時送信します。
既定で実時間に合わせて送信し、途中・確定結果を表示します。`--fast`では高速送信して確定結果を確認できます。

```sh
transcription_server/.venv/bin/python -m transcription_server.transcribe_wav \
    virtual_mic/samples/speaker1.wav virtual_mic/samples/speaker2.wav \
    --output /tmp/local-transcription-report.json
```

多チャンネルの混合WAVを直接指定せず、個々の原音またはGSCのモノラル出力を指定してください。
`--url`で別ホスト・別ポートへ接続できます。

## テスト

```sh
# リポジトリの既存開発環境で実行。実モデルのダウンロードは行いません。
python -m pytest transcription_server/tests -q

# ASR環境だけで実行する場合。micarrayxクライアント結合テストは依存未導入ならskipします。
transcription_server/.venv/bin/python -m pip install pytest
transcription_server/.venv/bin/python -m pytest transcription_server/tests -q
```

PCM形式・変換の連続性、日本語文字列の途中結果、互換イベント、発話ID、確定順序、
2音源の既存クライアント接続、不正要求、推論失敗、音声/接続/キュー上限、
推論中の受信応答性、認証をモデル不要のテストで検証します。
実際の認識品質はWAV確認ツールとReact経由の実音声で確認してください。

## この環境での実認識確認

2026-12-04にRTX 6000 Adaの1基で、faster-whisper 1.2.1、CTranslate2 4.9.1、
`turbo`・float16を使用して確認しました。
同梱の`virtual_mic/samples/speaker1.wav`と`speaker2.wav`を2接続で同時送信し、
それぞれ以下の独立した確定結果を取得しました。

- speaker1: `This is the first speaker, apples, oranges, and bananas are on the table.`
- speaker2: `You are listening to the second speaker. The train will arrive in five minutes.`

この測定では言語を`en`に固定し、最初のdeltaは送信開始後1.62秒・1.68秒、
commit送信から確定までは約0.066秒・0.064秒でした。一般的な遅延の保証ではありません。
言語自動判定でも`sample/jinsei.wav`の0chから日本語の確定結果を取得しました。

実snd-aloop、`07play_wav2.sh`、オンラインMUSIC/GSC、ローカルASR、Reactを接続した確認では、
0°側に`Apples, oranges, and bananas are on the table`、
90°側に`The train will arrive in five minutes`を含む途中・確定テキストを表示できました。
この確認はクライアント側の最大発話長を6秒にして行いました。
片方の停止時にも他方が継続し、390 px幅での表示、ブラウザーのJavaScriptエラーがないことも確認しています。
実モデルの同時認識は2音源で検証しており、8音源時の速度は未測定です。
約0.26秒だけを送信して停止した断片では、元の文章にない`Thank you.`という結果も出ました。
短い断片やGSC残留音の認識精度は、実際の入力に合わせた評価が必要です。

### Qwen3-ASRの確認

同日にQwen3-ASR-1.7B、qwen-asr 0.0.6、Transformers 4.57.6、
PyTorch 2.6.0+cu124、bfloat16で、RTX 6000 Adaの1基を使用して確認しました。
上記2つの英語WAVを同時送信し、それぞれ元の英文に対応する確定全文を取得しました。
最初のdeltaは約1.95秒・2.29秒、commit後の確定は約0.53秒・0.72秒でした。
この測定中は日本語WAVの単発認識も同じモデルへ送り、`人生楽しい。`という結果を取得しています。
途中結果と確定全文が、`--verbose`時のログへ日本語を含めて出力されることも確認しました。

実snd-aloopからGSCを経由する確認でも、0°側では`Apples, oranges, and bananas are on the table`、
90°側では`The train will arrive in five minutes`を含む途中・確定テキストをReactへ表示できました。
片方の書き起こし停止中も他方は継続し、ブラウザーのJavaScriptエラーはありませんでした。
この確認は最大発話長6秒、2音源で行っています。多音源時の速度を保証する値ではありません。

実装に用いた資料：
[faster-whisper](https://github.com/SYSTRAN/faster-whisper)、
[Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR)、
[LocalAgreement](https://github.com/ufal/whisper_streaming)、
[websockets](https://websockets.readthedocs.io/en/stable/reference/asyncio/server.html)。
