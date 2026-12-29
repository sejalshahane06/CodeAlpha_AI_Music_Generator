# AI Music Studio

**AI Music Studio** is an interactive, inference-only web application built with **Python** and **Streamlit** for generating, listening to, comparing, and analyzing symbolic piano music using four pretrained deep learning models trained on **MAESTRO v3**.

> **Important:** Neither the **MAESTRO v3 dataset** nor the **four pretrained `.pt` model checkpoints** are included in this Git repository. See [Downloading & Installing Model Checkpoints](#downloading--installing-model-checkpoints) below to run live generation locally.

---

## Project Overview & Objectives

This project explores expressive symbolic piano music generation by comparing four sequence-modeling approaches using a shared four-attribute event representation (**Pitch**, **Duration**, **Velocity**, and **Time Shift**) over a `64`-event context window.

**Key objectives:**
1. Implement and evaluate recurrent (**LSTM**), attention-based (**Transformer**), and hybrid (**Hybrid LSTM-Transformer**) architectures under a unified training and test pipeline.
2. Address the **short-duration collapse** observed in the original Hybrid model through a **duration-weighted fine-tuning experiment** (**Weighted Hybrid**).
3. Wrap the pretrained models in a clean, approachable, consumer-style studio interface with built-in example seeding, optional MIDI upload, real-time WAV synthesis, verified model comparisons, and interactive MIDI analysis.

---

## Application Screenshots

| Home | Create Music |
| :---: | :---: |
| ![Home Page](assets/screenshots/1_home.png) | ![Create Music Page](assets/screenshots/2_create_music.png) |

| Compare Models | Music Analysis |
| :---: | :---: |
| ![Compare Models Page](assets/screenshots/3_compare_models.png) | ![Music Analysis Page](assets/screenshots/4_music_analysis.png) |

---

## Dataset Information (MAESTRO v3)

> > **Dataset not included:** The MAESTRO v3 MIDI files are **not** bundled in this repository due to size and redistribution boundaries. You can obtain the dataset independently from the official [Magenta project page](https://magenta.tensorflow.org/datasets/maestro) for research and reproducibility purposes.

| Property | Value |
| --- | --- |
| Dataset | MAESTRO v3 (expressive piano MIDI performances) |
| Total MIDI records | `1,276` |
| Training split | `962` |
| Validation split | `137` |
| Test split | `177` |
| Event representation | Pitch, Duration, Velocity, and Time Shift |
| Sequence length | `64` events |
| Pitch range | MIDI `21–108` (`88` classes) |
| Duration bins | `100` classes (`0.05s` step, **1-indexed** `1..100` in a `101`-row embedding) |
| Velocity bins | `16` bins |
| Time shift bins | `201` bins (`0.01s` step) |

---

## Research Problem & Weighted-Duration Experiment

During evaluation of the original **Hybrid LSTM-Transformer**, generated sequences exhibited **short-duration collapse** — frequently over-predicting the shortest duration bin (`0.05s`) because very short note durations dominate the natural training distribution.

To investigate this, the **Weighted Hybrid** model was fine-tuned from the original Hybrid architecture using **duration class weights** in the training loss (`learning_rate = 0.0001`).

- Because Weighted Hybrid optimizes a **weighted training objective**, its validation loss (`2.4086*`) is **not directly comparable** to the unweighted validation losses of LSTM (`2.3577`), Transformer (`2.1431`), and original Hybrid (`2.1330`).
- On the shared unweighted held-out **test evaluation**, Weighted Hybrid achieved the highest **pitch (`32.5965%`)**, **velocity (`33.4836%`)**, and **timing (`29.6764%`)** accuracy, while trading a modest reduction in raw duration accuracy (`49.4846%` vs. `50.7541%`).

---

## Models

The three PyTorch model architectures are implemented in the project's `models/` directory. All four pretrained checkpoints were verified to load successfully using strict state-dictionary matching (`strict=True`):
| Model | Class | Checkpoint | Parameters | Description |
| --- | --- | --- | ---: | --- |
| **LSTM** | `LSTMMusicGenerator` | `lstm_best.pt` | `1,052,885` | Two-layer recurrent baseline capturing local sequential phrasing step by step. |
| **Transformer** | `TransformerMusicGenerator` | `transformer_best.pt` | `2,271,061` | Four-layer causal self-attention encoder attending across the entire `64`-event window. |
| **Hybrid** | `HybridMusicGenerator` | `hybrid_best.pt` | `1,743,189` | Combines a one-layer LSTM with two causal Transformer encoder layers. |
| **Weighted Hybrid** | `HybridMusicGenerator` | `hybrid_weighted_best.pt` | `1,743,189` | Same Hybrid architecture fine-tuned with duration class weights to reduce short-duration collapse. |

---

## Verified Held-Out Test Results

Exact metrics stored in [results/final_test_results.csv](results/final_test_results.csv) (`177` held-out MAESTRO v3 test recordings):

| Metric | LSTM | Transformer | Hybrid | Weighted Hybrid |
| --- | ---: | ---: | ---: | ---: |
| Validation Loss | 2.3577 | 2.1431 | 2.1330 | 2.4086* |
| Test Loss | 2.2794 | 2.0431 | **2.0379** | 2.0439 |
| Pitch Accuracy | 11.9967% | 30.8282% | 31.0732% | **32.5965%** |
| Duration Accuracy | 48.9137% | 50.7135% | **50.7541%** | 49.4846% |
| Velocity Accuracy | 30.4861% | 32.8775% | 32.6185% | **33.4836%** |
| Time Accuracy | 26.6927% | 29.0605% | 29.0384% | **29.6764%** |

*\*Weighted Hybrid validation loss (`2.4086`) comes from its weighted training objective and is **NOT directly comparable** to the other models' unweighted validation losses.*

No single model is universally best across every metric:
- **Original Hybrid** achieves the **lowest test loss** (`2.0379`) and **highest duration accuracy** (`50.7541%`).
- **Weighted Hybrid** achieves the **highest pitch** (`32.5965%`), **velocity** (`33.4836%`), and **timing** (`29.6764%`) accuracy.

---

## Downloading & Installing Model Checkpoints

The four trained PyTorch checkpoints total approximately 78 MB. They are excluded from Git via `.gitignore` to keep the repository lightweight.

Pretrained checkpoint files will be distributed separately through the project's [GitHub Releases](https://github.com/sejalshahane06/CodeAlpha_AI_Music_Generator/releases). Once published, download all four checkpoint files and place them inside the `checkpoints/` directory.

Place all four files inside the `checkpoints/` directory using these **exact filenames**:

```text
checkpoints/
├── lstm_best.pt              (~12.1 MB)
├── transformer_best.pt       (~26.1 MB)
├── hybrid_best.pt            (~20.0 MB)
└── hybrid_weighted_best.pt   (~20.0 MB)
```

Once placed there, the **Create Music** page automatically detects them, verifies `strict=True` architecture compatibility, and enables generation with no further configuration.

---

## Installation & Launch

### 1. Create a virtual environment and install dependencies

```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Optional: Enable WAV Audio Playback (FluidSynth)

MIDI generation, download, and analysis work out of the box. For in-browser WAV audio playback and WAV download, install **FluidSynth** (a General MIDI SoundFont, `TimGM6mb.sf2`, is already bundled with `pretty_midi` and auto-detected):

- **Windows:** Extract an official FluidSynth release zip into `tools/fluidsynth/` (or run `choco install fluidsynth`).
- **macOS:** `brew install fluid-synth`
- **Ubuntu / Debian / Colab:** `sudo apt-get install fluidsynth`

You can also override discovery with the `FLUIDSYNTH_PATH` and `SOUNDFONT_PATH` environment variables, or place any custom `.sf2` SoundFont (such as `FluidR3_GM.sf2`) inside `assets/`.

### 3. Launch the application

```bash
python -m streamlit run app.py
```

*(Using `python -m streamlit` guarantees Streamlit runs in the same Python environment containing PyTorch and `pretty_midi`.)*

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## Repository Structure

```text
CodeAlpha_AI_Music_Generator/  
├── LICENSE                            # MIT License
├── README.md
├── requirements.txt
├── .gitignore
├── app.py                             # Multi-page Streamlit entry point
├── .streamlit/config.toml             # Light studio theme configuration
├── assets/
│   ├── default_seed.mid               # Built-in 64-note example seed (BWV 846 opening)
│   ├── hero_waveform.svg              # Hero section illustration
│   └── screenshots/                   # Captured app page screenshots
├── checkpoints/
│   └── README.md                      # Place downloaded .pt checkpoints here
├── models/                             # PyTorch model architectures and checkpoint loader
├── pages/                             # Home, Create Music, Compare Models, Music Analysis
├── results/
│   └── final_test_results.csv         # Verified held-out test metrics
├── services/                          # Config, MIDI, generation, FluidSynth, analysis
├── tests/
│   └── test_studio.py                 # Automated unit & checkpoint verification tests
└── utils/
    └── ui.py                          # Shared styling & consumer UI components
```

---

## License

This project is released under the **MIT License**. See [LICENSE](LICENSE) for full details.
