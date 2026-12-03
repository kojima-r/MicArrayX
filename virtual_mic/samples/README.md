# 2方向再生用の音声

`07play_wav2.sh` が既定で使う、内容と声の異なるモノラル16bit PCM・16kHzの音声です。
音声は同梱しているため、スクリプトの実行時に音声合成ソフトやネット接続は不要です。

| WAV | 既定の方向 | 内容 | 合成音声 |
| --- | --- | --- | --- |
| `speaker1.wav` | 0° | This is the first speaker. Apples, oranges, and bananas are on the table. | Flite `kal16` |
| `speaker2.wav` | 90° | You are listening to the second speaker. The train will arrive in five minutes. | Flite `slt` |

このテスト用に作成した文章を、FFmpegの`flite`フィルターで音声化しました。
再生成する場合は、対応する文章をUTF-8のテキストファイルに保存して次のように実行します。

```sh
ffmpeg -f lavfi -i 'flite=voice=kal16:textfile=speaker1.txt' -ar 16000 -ac 1 -c:a pcm_s16le speaker1.wav
ffmpeg -f lavfi -i 'flite=voice=slt:textfile=speaker2.txt' -ar 16000 -ac 1 -c:a pcm_s16le speaker2.wav
```

手元のWAVを使う場合は、`sh 07play_wav2.sh first.wav second.wav` と指定できます。
