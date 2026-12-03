"""Transcribe the Common Voice cv-valid-dev clips through the ASR API."""
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = REPO_ROOT / "common_voice" / "cv-valid-dev.csv"
# The CSV's filename column already starts with "cv-valid-dev/".
AUDIO_FOLDER = REPO_ROOT / "common_voice" / "cv-valid-dev"
SAVE_PATH = REPO_ROOT / "asr" / "cv-valid-dev-saved.csv"
API_URL = "http://localhost:8001/asr"


def transcribe_audio(file_path):
    """Send an audio file to the ASR API and return the transcription."""
    try:
        with open(file_path, "rb") as audio_file:
            response = requests.post(API_URL, files={"file": audio_file}, timeout=300)
        response.raise_for_status()
        return response.json().get("transcription", "")
    except requests.exceptions.RequestException as e:
        print(f"Error transcribing {file_path}: {e}")
        return ""


def main():
    df = pd.read_csv(CSV_PATH)
    if "generated_text" not in df.columns:
        df["generated_text"] = ""

    missing = 0
    for index, filename in tqdm(df["filename"].items(), total=len(df), desc="Transcribing"):
        audio_path = AUDIO_FOLDER / filename
        if not audio_path.is_file():
            missing += 1
            continue
        df.at[index, "generated_text"] = transcribe_audio(audio_path)

    if missing == len(df):
        raise SystemExit(f"No audio files found under {AUDIO_FOLDER}; nothing saved.")
    if missing:
        print(f"Skipped {missing} missing audio files.")

    df.to_csv(SAVE_PATH, index=False)
    print(f"Transcription complete. CSV saved to {SAVE_PATH}.")


if __name__ == "__main__":
    main()
