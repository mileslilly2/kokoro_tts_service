#!/usr/bin/env python3
# Flask microservice for Kokoro TTS (CPU-compatible)

from flask import Flask, request, send_file, jsonify
from kokoro import KPipeline
import numpy as np, io, soundfile as sf, time

app = Flask(__name__)

# Load Kokoro ONNX model once at startup
print(f"[{time.strftime('%H:%M:%S')}] 🔧 Loading Kokoro model (CPU mode)...")
pipe = KPipeline(lang_code='a')  # American English

@app.route("/tts", methods=["POST"])
def tts():
    """POST { "text": "...", "voice": "af_heart" } → WAV audio"""
    data = request.get_json(force=True)
    text = data.get("text", "").strip()
    voice = data.get("voice", "af_heart")

    if not text:
        return jsonify({"error": "No text provided"}), 400

    try:
        print(f"[{time.strftime('%H:%M:%S')}] 🎙 Synthesizing {len(text)} chars...")
        audio, sr = pipe(text, voice=voice)
        buf = io.BytesIO()
        sf.write(buf, audio, sr, format="WAV")
        buf.seek(0)
        return send_file(buf, mimetype="audio/wav")
    except Exception as e:
        print(f"❌ Error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/", methods=["GET"])
def root():
    return jsonify({"status": "ok", "model": "Kokoro", "lang": "en"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000)
