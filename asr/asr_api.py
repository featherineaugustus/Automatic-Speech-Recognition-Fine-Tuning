"""ASR inference service built on Facebook's wav2vec2 model."""
import torch
import torchaudio
from flask import Flask, jsonify, request
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

# facebook/wav2vec2-large-960h also works if you have the compute for it.
MODEL_NAME = "facebook/wav2vec2-base-960h"
SAMPLE_RATE = 16000

app = Flask(__name__)

processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME)
model = Wav2Vec2ForCTC.from_pretrained(MODEL_NAME)
model.eval()


@app.route("/ping", methods=["GET"])
def ping():
    return "pong"


@app.route("/asr", methods=["POST"])
def asr():
    if "file" not in request.files:
        return jsonify(error="No file uploaded"), 400

    # The upload is decoded in memory; nothing is written to disk by the service.
    try:
        waveform, sample_rate = torchaudio.load(request.files["file"])
    except Exception as e:
        app.logger.error("Could not decode audio: %s", e)
        return jsonify(error="Could not decode audio file"), 400

    try:
        waveform = waveform.mean(dim=0)  # downmix to mono
        if sample_rate != SAMPLE_RATE:
            waveform = torchaudio.functional.resample(waveform, sample_rate, SAMPLE_RATE)

        inputs = processor(waveform.numpy(), sampling_rate=SAMPLE_RATE, return_tensors="pt")
        with torch.no_grad():
            logits = model(inputs.input_values).logits
        transcription = processor.batch_decode(logits.argmax(dim=-1))[0]
    except Exception:
        app.logger.exception("Transcription failed")
        return jsonify(error="Internal Server Error"), 500

    duration = waveform.shape[0] / SAMPLE_RATE
    return jsonify(transcription=transcription, duration=str(duration))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8001)
