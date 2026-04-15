"""
Hellum Hub — Sample Test Server

FastAPI-based WebSocket server for testing the Hellum Hub firmware.
Provides streaming Speech-to-Text (Vosk) and Text-to-Speech (pyttsx3)
without external API dependencies.

Usage:
    pip install -r requirements.txt
    python server.py

    # Download Vosk model (one-time):
    # https://alphacephei.com/vosk/models
    # Extract to ./vosk-model/ or set VOSK_MODEL_PATH env var
"""

import asyncio
import io
import json
import logging
import os
import struct
import wave
from pathlib import Path

import numpy as np
import pyttsx3
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from vosk import Model, KaldiRecognizer

# ── Configuration ─────────────────────────────────────────────
SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2  # 16-bit
VOSK_MODEL_PATH = os.getenv("VOSK_MODEL_PATH", "./vosk-model")
TTS_RATE = 150      # Words per minute
TTS_VOLUME = 0.9
HOST = "0.0.0.0"
PORT = 8000

# ── Logging ───────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("HellumServer")

# ── FastAPI app ───────────────────────────────────────────────
app = FastAPI(title="Hellum Hub Test Server", version="1.0.0")

# ── Vosk model (loaded once at startup) ───────────────────────
vosk_model: Model = None


def load_vosk_model():
    """Load the Vosk speech recognition model."""
    global vosk_model
    model_path = Path(VOSK_MODEL_PATH)

    if not model_path.exists():
        logger.error(
            f"Vosk model not found at '{model_path}'. "
            "Please download a model from https://alphacephei.com/vosk/models "
            f"and extract it to '{model_path}/' or set VOSK_MODEL_PATH env var."
        )
        logger.info(
            "Quick start: wget https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip"
            " && unzip vosk-model-small-en-us-0.15.zip && mv vosk-model-small-en-us-0.15 vosk-model"
        )
        raise FileNotFoundError(f"Vosk model not found at {model_path}")

    logger.info(f"Loading Vosk model from '{model_path}'...")
    vosk_model = Model(str(model_path))
    logger.info("Vosk model loaded successfully")


# ── TTS Engine ────────────────────────────────────────────────
def synthesize_tts(text: str) -> bytes:
    """
    Synthesize speech from text using pyttsx3.
    Returns raw 16-bit mono PCM at 16kHz.
    """
    logger.info(f"Synthesizing TTS: '{text}'")

    engine = pyttsx3.init()
    engine.setProperty("rate", TTS_RATE)
    engine.setProperty("volume", TTS_VOLUME)

    # Save to a temporary WAV file
    tmp_path = "/tmp/hellum_tts_output.wav"
    engine.save_to_file(text, tmp_path)
    engine.runAndWait()

    # Read the WAV and convert to 16kHz 16-bit mono PCM
    try:
        with wave.open(tmp_path, "rb") as wf:
            orig_rate = wf.getframerate()
            orig_channels = wf.getnchannels()
            orig_width = wf.getsampwidth()
            n_frames = wf.getnframes()
            raw_data = wf.readframes(n_frames)

        # Convert to numpy array
        if orig_width == 2:
            audio = np.frombuffer(raw_data, dtype=np.int16)
        elif orig_width == 1:
            audio = np.frombuffer(raw_data, dtype=np.uint8).astype(np.int16) * 256
        elif orig_width == 4:
            audio = (np.frombuffer(raw_data, dtype=np.int32) >> 16).astype(np.int16)
        else:
            logger.error(f"Unsupported sample width: {orig_width}")
            return b""

        # Convert to mono if stereo
        if orig_channels > 1:
            audio = audio.reshape(-1, orig_channels)[:, 0]

        # Resample to 16kHz if needed
        if orig_rate != SAMPLE_RATE:
            ratio = SAMPLE_RATE / orig_rate
            new_len = int(len(audio) * ratio)
            indices = np.linspace(0, len(audio) - 1, new_len).astype(int)
            audio = audio[indices]

        pcm_bytes = audio.astype(np.int16).tobytes()
        duration_s = len(audio) / SAMPLE_RATE
        logger.info(f"TTS generated: {len(audio)} samples ({duration_s:.2f}s)")

        return pcm_bytes

    except Exception as e:
        logger.error(f"TTS synthesis failed: {e}")
        return b""
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


# ── WebSocket endpoint ────────────────────────────────────────
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket handler for Hellum Hub communication.

    Protocol:
      Client → Server: binary (raw 16kHz 16-bit PCM)
      Client → Server: text   (JSON, e.g. {"event": "stop"})
      Server → Client: binary (raw 16kHz 16-bit PCM TTS audio)
      Server → Client: text   (JSON, e.g. {"status": "completed"})
    """
    await websocket.accept()
    logger.info("Client connected")

    # Create a Vosk recognizer for this session
    recognizer = KaldiRecognizer(vosk_model, SAMPLE_RATE)
    recognizer.SetWords(True)

    audio_buffer = bytearray()
    session_active = True

    try:
        while session_active:
            try:
                message = await asyncio.wait_for(
                    websocket.receive(), timeout=30.0
                )
            except asyncio.TimeoutError:
                # Send heartbeat
                await websocket.send_json({"event": "heartbeat"})
                continue

            if "bytes" in message:
                # ── Binary audio data from client ─────────────
                audio_data = message["bytes"]
                audio_buffer.extend(audio_data)

                # Feed to Vosk for streaming recognition
                if recognizer.AcceptWaveform(audio_data):
                    result = json.loads(recognizer.Result())
                    partial_text = result.get("text", "")
                    if partial_text:
                        logger.info(f"Partial STT: '{partial_text}'")

            elif "text" in message:
                # ── Text/JSON message from client ─────────────
                try:
                    event = json.loads(message["text"])
                except json.JSONDecodeError:
                    logger.warning(f"Invalid JSON: {message['text']}")
                    continue

                if event.get("event") == "stop":
                    logger.info("Client signaled stop — processing final audio")

                    # Get final recognition result
                    final_result = json.loads(recognizer.FinalResult())
                    recognized_text = final_result.get("text", "").strip()

                    if not recognized_text:
                        recognized_text = "nothing"

                    logger.info(f"Final STT result: '{recognized_text}'")

                    # Generate response
                    response_text = f"You said: {recognized_text}"
                    logger.info(f"Response: '{response_text}'")

                    # Synthesize TTS
                    tts_audio = await asyncio.get_event_loop().run_in_executor(
                        None, synthesize_tts, response_text
                    )

                    if tts_audio:
                        # Stream TTS audio back in chunks
                        chunk_size = 1024 * 2  # 1024 samples = 64ms
                        offset = 0

                        while offset < len(tts_audio):
                            chunk = tts_audio[offset:offset + chunk_size]
                            await websocket.send_bytes(chunk)
                            offset += chunk_size
                            # Small delay to simulate streaming
                            await asyncio.sleep(0.01)

                        logger.info(f"TTS streamed: {len(tts_audio)} bytes")

                    # Send completion signal
                    await websocket.send_json({"status": "completed"})
                    logger.info("Response completed")

                    # Reset recognizer for next interaction
                    recognizer = KaldiRecognizer(vosk_model, SAMPLE_RATE)
                    recognizer.SetWords(True)
                    audio_buffer.clear()

    except WebSocketDisconnect:
        logger.info("Client disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
    finally:
        logger.info("Session ended")


# ── Health check ──────────────────────────────────────────────
@app.get("/health")
async def health_check():
    return {
        "status": "ok",
        "model_loaded": vosk_model is not None,
        "sample_rate": SAMPLE_RATE,
    }


# ── Startup ───────────────────────────────────────────────────
@app.on_event("startup")
async def startup_event():
    load_vosk_model()
    logger.info(f"Hellum Test Server ready on {HOST}:{PORT}")
    logger.info("WebSocket endpoint: ws://HOST:PORT/ws")


# ── Main ──────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
