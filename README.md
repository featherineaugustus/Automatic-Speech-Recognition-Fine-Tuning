# ASR Microservice and Fine-Tuning with `wav2vec2`

An Automatic Speech Recognition (ASR) project built on Facebook's
[`wav2vec2-base-960h`](https://huggingface.co/facebook/wav2vec2-base-960h):

- An HTTP transcription service, runnable locally or in Docker
- Fine-tuning on the Common Voice dataset
- Hotword and semantic-similarity detection on the transcripts

The base model is used instead of `wav2vec2-large-960h` because of limited local compute.

## Results

Word Error Rate (WER) on `cv-valid-dev` (4,076 clips), lower is better:

| Model                                | WER     |
| ------------------------------------ | ------- |
| `facebook/wav2vec2-base-960h`        | 0.14385 |
| Fine-tuned (`wav2vec2-base-960h-cv`) | 0.10812 |

Predictions are lowercased before scoring because the model outputs uppercase and the references are lowercase.

## Repository structure

```
├── asr/                      # Transcription service
│   ├── asr_api.py            # Flask API
│   ├── cv-decode.py          # Transcribes cv-valid-dev through the API
│   ├── cv-decode.ipynb       # Same, plus an in-process variant and base-model WER
│   ├── main_api_testing.ipynb
│   └── cv-valid-dev-saved.csv            # Base-model transcripts
├── asr-train/                # Fine-tuning
│   ├── cv-train-2a.ipynb     # Preprocessing, training, evaluation
│   ├── vocab.json
│   ├── wav2vec2-base-960h-cv-check/      # Config and TensorBoard logs (no weights)
│   └── cv-valid-dev-saved.csv            # Fine-tuned transcripts
├── hotword-detection/
│   ├── cv-hotword-5a.ipynb               # Exact phrase matching
│   ├── cv-hotword-similarity-5b.ipynb    # Embedding similarity
│   ├── detected.txt                      # Files containing a hotword
│   ├── cv-valid-dev-saved.csv            # Input: fine-tuned transcripts
│   └── cv-valid-dev-with-similarity.csv  # Output of 5b
├── common_voice/             # Dataset CSVs (audio not included)
├── reports/
│   ├── training-report.pdf   # Model comparison and proposed improvements
│   ├── essay-ssl.pdf         # Self-supervised learning for dysarthric speech
│   └── results.txt           # WER summary
├── main_build_docker.ipynb   # Docker build and run commands
├── Dockerfile
└── requirements.txt
```

## Setup

Use Python 3.9 (as in the Docker image) or 3.12. The upper bounds in `requirements.txt` are deliberate; for example, `pandas` 3 breaks the pinned `datasets` version.

```bash
git clone https://github.com/featherineaugustus/Automatic-Speech-Recognition-Fine-Tuning.git
cd Automatic-Speech-Recognition-Fine-Tuning
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Dataset

Download [Common Voice from Kaggle](https://www.kaggle.com/datasets/mozillaorg/common-voice) and place the audio folders under `common_voice/`. The CSV `filename` values include the folder name, so the layout is nested:

```
common_voice/
├── cv-valid-dev.csv
├── cv-valid-dev/cv-valid-dev/sample-000000.mp3
└── cv-valid-train/cv-valid-train/sample-000000.mp3
```

Run each notebook from its own folder; paths are relative to it.

## ASR service

```bash
python asr/asr_api.py            # serves on port 8001
```

```bash
curl http://localhost:8001/ping                         # pong
curl -F "file=@path/to/file.mp3" http://localhost:8001/asr
```

Example response (`duration` is in seconds):

```json
{ "transcription": "HELLO WORLD", "duration": "3.21" }
```

A missing or undecodable file returns HTTP 400.

### Docker

```bash
docker build -t asr-api .
docker run -p 8001:8001 asr-api
```

`main_build_docker.ipynb` has the same commands as notebook cells. The model is downloaded when the container starts, so the first request has to wait for it. Uploads are not saved by the service.

### Transcribe Common Voice

With the service running:

```bash
python asr/cv-decode.py
```

This transcribes `cv-valid-dev` and writes `asr/cv-valid-dev-saved.csv` with a `generated_text` column.

## Fine-tuning

`asr-train/cv-train-2a.ipynb` trains on the first 1,000 rows of `cv-valid-train` with a 70/30 train/validation split, then evaluates on `cv-valid-dev`. The model and tokenizer are saved to `asr-train/wav2vec2-base-960h-cv/`, which is not tracked by git. A CUDA GPU is needed (`fp16=True`).

## Hotword detection

Hotwords: **"be careful"**, **"destroy"**, **"stranger"**.

- `cv-hotword-5a.ipynb` writes the filenames of transcripts containing a hotword to `detected.txt`.
- `cv-hotword-similarity-5b.ipynb` embeds transcripts with [`hkunlp/instructor-large`](https://huggingface.co/hkunlp/instructor-large) and adds a boolean `similarity` column, true when the closest hotword scores at least 0.85.

**Limitation:** the similarity scores fall in a narrow band, and the 0.85 threshold was chosen from their distribution, not validated against labelled data. Some flagged sentences are unrelated to the hotwords, so treat the column as a rough signal.
