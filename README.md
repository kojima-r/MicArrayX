# MicArrayX

[![Tests](https://github.com/kojima-r/MicArrayX/actions/workflows/tests.yml/badge.svg)](https://github.com/kojima-r/MicArrayX/actions/workflows/tests.yml)

A signal processing library for multi-channel sound recorded by a microphone array.

- Simulation of microphone array recording: 
a multi-channel recording is simulated using a single-channel sound source file (wav file) and a transfer function or geometric calculation.
- Localization and separation: this library also implements basic algorithms for sound source localization and sound source separation, including MUSIC, Wiener filtering, and GSC beamforming.


# Installation

Python 3.10 or later is required. Runtime dependencies include NumPy, SciPy,
Matplotlib, Seaborn, and HARK_TF_Parser.

For development with modern NumPy and SciPy, create a separate conda environment.
Run the commands below from the repository root. If `HARK_TF_Parser/` is not
already present, first clone it with
`git clone https://github.com/kojima-r/HARK_TF_Parser.git`.

```sh
conda env create -f environment.yml
conda activate micarrayx-test
python -m pip install -e ./HARK_TF_Parser -e '.[test]'
python -m pytest -q
```

The test suite has been verified with Python 3.12, NumPy 2.5.5, and SciPy 1.18.1.
The environment file leaves library versions open so new environments receive
current compatible releases. The previous requirements contained obsolete
environment-specific pins; runtime dependencies are now also declared in `setup.py`.

For installation directly from GitHub:

```sh
python -m pip install git+https://github.com/kojima-r/HARK_TF_Parser.git
python -m pip install git+https://github.com/kojima-r/MicArrayX.git
```

## Tests and numerical conventions

The [Tests workflow](.github/workflows/tests.yml) runs automatically on every
push and pull request using Ubuntu and Python 3.12. It checks out HARK_TF_Parser,
installs both projects with `python -m pip install -e ./HARK_TF_Parser -e '.[test]'`,
and runs `python -m pytest -q`. The badge above shows the workflow status and
links to its run history.

`python -m pytest -q` runs deterministic unit and command integration tests.
Tests generate short PCM WAV files and HARK transfer-function archives locally;
they use the real HARK parser and require no example downloads or HARK executable.
The simulation, MUSIC localization, and separation pipeline is covered together.

The tests are organized into:

- `tests/test_util.py`: PCM WAV input/output, STFT/ISTFT, and direction utilities.
- `tests/test_signal_processing.py`: simulation, MUSIC, peak tracking, and filters.
- `tests/test_commands.py`: module imports, installed command entry points, audio
  format preservation, and the simulation/localization/separation pipeline.

To run only the command integration tests in the development environment:

```sh
python -m pytest -q tests/test_commands.py
```

### Numerical conventions

- Audio arrays use `(channel, sample)` order. PCM widths of 8, 16, 24, and 32 bits
  are supported; 8-bit samples are centered around zero in memory. Writes clip to
  the PCM range instead of wrapping on overflow.
- STFT pads the last frame with zeros. ISTFT divides by the sum of squared
  windows, correcting the previous attenuation. Its output includes this padding;
  trim to the original sample count when an exact duration is needed. Window
  positions with zero overlap weight cannot be reconstructed.
- MUSIC direction columns follow `tf_config["tf"]` insertion order, including
  transfer functions with nonconsecutive IDs.
- MUSIC steering vectors use the measured transfer function, including its
  amplitude differences between microphones (`steering="amplitude"`, the default).
  This uses body shadowing as a direction cue and gives sharper peaks on real
  TAMAGO recordings. `steering="phase"` (`--music_steering phase` offline,
  `--music-steering phase` online) restores the previous unit-magnitude vectors.
- MUSIC analysis uses HARK MultiFFT's default CONJ window ("complex window",
  real-valued; `micarrayx.make_window("conj", 512)`). `--stft_window hamming`
  offline or `--stft-window hamming` online restores the previous Hamming window.
  Simulation, Wiener and GSC processing still use the Hamming window.
- The broadband MUSIC spectrum weights each frequency bin by the square root of
  the largest eigenvalue of its unnormalized correlation matrix, as HARK
  LocalizeMUSIC's eq. (16) with `ENABLE_EIGENVALUE_WEIGHT=true`
  (`eigenvalue_weight="unnormalized"`, the default; uniform weighting then uses
  W=1 per bin, and samples are scaled to ±1 full scale). This power, and therefore
  the useful `--thresh`, rises with the input level: about +20 dB for a 10x
  louder input. `normalized` divides the weights by their mean (level
  independent); `none` restores the previous unweighted average
  (`--music_eigenvalue_weight` offline, `--music-eigenvalue-weight` online).
- MUSIC searches 500-2800 Hz by default, as HARK LocalizeMUSIC does
  (`--min_freq`/`--max_freq` offline, `--min-freq`/`--max-freq` online).
- Online localization can be limited to an azimuth range (`--min-deg`/`--max-deg`,
  `OnlineMUSIC(min_deg=..., max_deg=...)`, or the dashboard). Only transfer functions
  in that inclusive range are used; other directions report `null` power, and a
  partial range does not wrap peaks around ±180°.
- `estimate_correlation` returns sample cross-covariance in signal units. This
  corrects the previous unit-variance normalization that changed Wiener gains.
  `wiener_filter_freq` averages covariance blocks into one stationary filter.

The current external HARK parser emits a NumPy 2.5 deprecation warning for
assigning `array.shape`. This does not prevent parsing or passing the tests.
The clone's source is left unchanged.

## Building API documentation

To build API documentation, install the optional tools with
`python -m pip install -e '.[docs]'`, then run `make -C docs all`.

# Tutorial

MicArrayX_tutorial.ipynb: https://drive.google.com/file/d/1JOuaxaddUbI7m9Tjm_LaFdjWkQL4Kf4o/view?usp=sharing



Python API: [Documentation](https://kojima-r.github.io/MicArrayX/micarrayx/index.html)


# Example

## Initialization

The following command downloads the HARK transfer-function archives used by the
examples. It requires `wget` and an internet connection; the test suite does not
require these downloads.

```sh
sh 00init_example.sh
```

## Simulation

The first example simulates the microphone array recording
where

- sound source: ./sample/jinsei.wav (0th channel is used)
- transfer function: ./sample/tamago_rectf.zip which simulates an 8-channel microphone array
- location of the sound source: zero-degree direction, i.e., in front of a microphone array.

This recorded sound is saved into ./sample/jinsei_recons.wav by the following commands:

```sh
sh 01run_sim_example.sh
```

```sh
tf=./sample/tamago_rectf.zip
wav=./sample/jinsei.wav
ch=0 # target channel of input wav files
dir=0 # degree

# generating sound
micarrayx-sim-tf ${tf} ${wav} ${ch} ${dir} 1 ./sample/jinsei_recons.wav
```

In this scripts, `micarrayx-sim-tf` command is used.

1. Transfer function file (HARK2.0 format)
2. Sound source wav file
3. Which channel of the input sound file is used
4. Sound source direction in degrees (`0` is in front of the array).
5. Output volume relative to the PCM peak after normalization; use `1` for full
   scale or a value between `0` and `1` to reduce the volume.
6. Output sound file (overwritten if it already exists).

## Localization

MUSIC (MUltiple SIgnal Classification) is a standard sound source localization method.
Use the multi-channel recording produced by the simulation above. The input
channels and sampling rate must match the transfer functions for the array.

```sh
tf=./sample/tamago_rectf.zip
wav=./sample/jinsei_recons.wav

micarrayx-localize-music ${tf} ${wav} \
  --out_npy test.npy \
  --out_full_npy test_full.npy \
  --out_fig ./music.png \
  --out_fig_with_bar ./music_bar.png \
  --out_spectrogram ./spectrogram.png \
  --out_setting ./music.json
```

1. Tranfer function file (HARK2.0 format) for a microphone array.
2. Sound source wav file recorded by the microphone array 1.

The remaining options are related to output files.

3. `--out_npy`: MUSIC spectorgram
4. `--out_full_npy`: MUSIC spectorgram for each frequency bin
5. `--out_fig`: heat-map plot of the MUSIC spectorgram
6. `--out_fig_with_bar`: heat-map plot with a color bar of the MUSIC spectorgram
7. `--out_spectrogram`: spectrogram
8. `--out_setting`: setting of input sound source and MUSIC methods

`micarrayx-localize-music` command only computes MUSIC spectrogram, i.e., the power of sounds for each direction.
To detect and localize sound sources, run the following command:

```sh
micarrayx-localize ./sample/tamago_rectf.zip ./sample/jinsei_recons.wav --thresh 50
```

`micarrayx-localize` perform the MUSIC method and thresholding with `--thresh` option.
This command detects the peak of MUSIC spectrogram and output the direction of sound souces.

## Virtual microphone and online localization (Linux/ALSA)

`virtual_mic/` provides Python scripts to name a preloaded `snd-aloop` cable and
stream a multichannel PCM WAV into it with PyAudio. `micarrayx.online` captures
the virtual microphone and incrementally computes MUSIC localization, retaining
overlap across audio blocks. Results are written as JSON Lines.

Install the optional audio dependency using `python -m pip install -e '.[online]'`
(PortAudio development files are required on Linux), or install `pyaudio` from
conda-forge into the development environment. After preparing the simulated
multichannel WAV with `sh 01run_sim_example.sh`, run:

```sh
sh 06run_online_music_exaple.sh
```

The example starts capture before WAV injection and writes results to
`temp/online_music.jsonl`. Both endpoints must have access to `/dev/snd` and use
matching audio formats. See [virtual_mic/README.md](virtual_mic/README.md) for
device configuration, separate sender/receiver commands, and Python API examples.

### Live server and React dashboard

Start the Python HTTP/SSE server and React dashboard in separate terminals:

```sh
# Terminal 1 (activate the Python environment first)
sh 07run_online_music_server.sh

# Terminal 2 (Node.js 22.12+ and npm required)
sh visualize/run.sh
```

Open `http://127.0.0.1:5173` to view MUSIC spectra, source directions, spectrum
history, and channel input levels. In a third terminal, run `sh 07play_wav.sh`
to generate and loop a known 90-degree multichannel test WAV, or pass a WAV path
to send an existing recording. The server captures `micarrayx_capture` continuously.
The Python server defaults to port 8000. See [visualize/README.md](visualize/README.md)
for audio injection, connection settings, the streaming API, and tests.
For a simultaneous two-source test, start the server with `--music-src-num 2`
and send two different bundled speech recordings at 0/90 degrees using
`sh 07play_wav2.sh`. To use your own recordings, run
`sh 07play_wav2.sh first.wav second.wav`; the default mixture duration is eight
seconds, and each recording repeats independently as needed.
For moving sources, run `sh 07play_wav2_move.sh`: the same voices travel
0→30→0 and 90→120→90 degrees over 24 seconds, then repeat. Use `--once` for
one cycle, `MOVE_RANGES` for signed angular excursions, and `TEST_DURATION`
for the cycle length. The generated WAV and trajectory JSON are saved in `temp/`.
Each detected direction also runs an independent, stateful online GSC. The
server streams its mono PCM16 audio and the dashboard displays its waveform,
RMS and peak levels. Use `--gsc-mode mv` for the MV fixed beam or `--no-gsc`
to disable enhanced audio; the default is DS-GSC.
Click a direction's playback button to listen to that enhanced audio in the
browser. Playback supports switching directions, volume adjustment and stop,
and continues while the visual display is paused.
The server associates localization results with persistent `source_id` values
using `SourceTracker` / `TrackerResult`. GSC keeps its processor, training history
and audio stream for the same source through movement and brief detection gaps.
Set `--tracker-max-diff` (degrees, default 10) and `--tracker-min-interval`
(seconds, default 1) to tune association. See [the tracking API](micarrayx/online/README.md).
The dashboard also edits MUSIC frequency limits, source count, detection
threshold and both tracking gates while streaming. Changes apply automatically
to the next STFT frame and synchronize across viewers, without restarting capture.
The same six parameters are available through `PATCH /api/config`.

## Separation

The following commands add noise to the simulated recording and apply filters:

```sh
micarrayx-make-noise sample/noise.wav --template ./sample/jinsei_recons.wav
micarrayx-mix ./sample/jinsei_recons.wav ./sample/noise.wav -o ./sample/jinsei_noise_mix.wav -N 1,1


micarrayx-filter-wiener ./sample/jinsei_noise_mix.wav ./sample/noise.wav --noise aaa
micarrayx-filter-wiener ./sample/jinsei_noise_mix.wav ./sample/jinsei.wav --tf ./sample/tamago_rectf.zip
micarrayx-filter-gsc    ./sample/tamago_rectf.zip    ./sample/jinsei_noise_mix.wav
```

The first two lines creates a noisy recording file:
`micarrayx-make-noise` outputs the white noise into `sample/noise.wav` with the same duration and channel as `./sample/jinsei_recons.wav`
The`micarrayx-mix`
command outputs  `./sample/jinsei_noise_mix.wav`, a mixture of `./sample/jinsei_recons.wav` and  `./sample/noise.wav ` at a ratio 1:1.

`micarrayx-filter-wiener` and  `micarrayx-filter-gsc` carries out a wiener filter and GSC filter, respectively.

Both commands accept `--theta DEGREES` to steer toward an azimuth. Zero degrees
is the default; omitting this option preserves the existing output. Angles are
matched to the nearest direction in the HARK transfer functions, including
negative angles and angles outside one full turn.

```sh
# Emphasize the 90-degree direction
micarrayx-filter-gsc sample/tamago_rectf.zip sample/jinsei_noise_mix.wav --theta 90
micarrayx-filter-wiener sample/jinsei_noise_mix.wav sample/jinsei.wav \
    --tf sample/tamago_rectf.zip --theta 90
```

GSC uses the selected direction for its fixed beamformer and blocking matrix.
Wiener keeps learning from the supplied reference WAVs and steers the learned
zero-degree filter using the transfer-function phase differences between zero
and the requested direction. Use reference/noise data for the zero-degree
baseline filter. A nonzero Wiener `--theta` requires `--tf`; the same steering
is supported with `--noise`. At zero degrees, reference-based filtering also
works without `--tf`, as before. Output filenames are unchanged.

### Online GSC from an ALSA virtual microphone

```sh
# Send the example WAV through snd-aloop, process it online, and save mono audio
sh 06run_online_filter_gsc_exaple.sh

# Explicit input and target direction; use the MV fixed beam inside GSC
sh 06run_online_filter_gsc_exaple.sh sample/tamago_rectf.zip sample/jinsei.wav \
    --theta 90 --mode mv
```

The example waits for capture to start, injects the WAV, then drains the received
audio and synthesis tail into `temp/online_gsc.wav`. Use `ONLINE_OUTPUT` to change
the path. The independent receiver is
`python -m micarrayx.online.filter_gsc TF_FILE --theta 90 --output result.wav`.

`micarrayx.filter.gsc.GSCFilter` owns the frequency-domain steering, blocking,
covariance estimation and cancellation, and is also used by the offline GSC
command. `micarrayx.online.OnlineGSC` only handles streaming STFT, training-window
scheduling and overlap-add reconstruction. See [virtual_mic/README.md](virtual_mic/README.md)
for parameters and the Python API.

### Live transcription of enhanced audio

For live transcription of enhanced sources, install `python -m pip install -e '.[online,transcription]'`,
set `OPENAI_API_KEY` in the Python server's environment, and restart
`07run_online_music_server.sh`. Enable 「テキスト化」 on each source card in the React UI.
Selected sources stream independently to `gpt-live-transcribe`, with partial and final text
shown by source ID. See [online transcription setup](micarrayx/online/README.md#強調音声のリアルタイム書き起こし).

## Utility commands and scripts

- `micarrayx-make-noise` creates a white noise sound file
- `micarrayx-sim-td` synthesizes a multi-channel sound from time difference without transfer function.
- `micarrayx/check_parseval.py` makes sure the Parseval equation holds (for checking FFT).

## Creating simulation data（under construction） 
```
./make_sim_wav.sh ./i1.wav ./i2.wav ./o1.wav ./o2.wav
```
This command simulates mixture sounds from 
`./i1.wav` and  `./i2.wav`, and 
outputs the re-separated sounds into 
`./o1.wav` and `./o2.wav`.
By default, simulation is performed such that there exists sound sources in the 0° and 90° directions)

In this scripts,
`example_hark/const_sep.py` launches HARK and separates the mixture sound from specified directions.


