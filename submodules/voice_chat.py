#!/usr/bin/env python3
"""
Submodule 1: Fluent Voice Chat with Project Introduction.
Records audio from mic, transcribes, chats with LLM.
Say "Tell me about this project" to hear a pre-written description.
Press Ctrl+C to exit.
"""

import time
import numpy as np
import sounddevice as sd

from faster_whisper import WhisperModel
from llama_cpp import Llama

# ========== CONFIGURATION ==========
# Paths to models
LLM_MODEL_PATH = "/home/g-vision-ecosystem/Documents/AgentHydra/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf"

# Audio settings
SAMPLE_RATE = 16000          # Whisper expects 16 kHz
RECORD_SECONDS = 15           # How long to listen (adjust as needed)
SILENCE_THRESHOLD = 0.01     # If RMS below this, user probably said nothing

# LLM settings
LLM_CONTEXT_SIZE = 2048
LLM_THREADS = 6              # Number of CPU threads (i5-8400 has 6 cores)

# ========== PROJECT INTRODUCTION ==========
PROJECT_INTRO = (
    "AgentHydra is an on‑device, multi‑modal AI assistant designed to run offline "
    "on modest hardware. It can hold fluent conversations, handle voice input, "
    "process images, and control external devices over the network. "
    "Built using Python, llama.cpp, and open‑source models, it respects privacy "
    "and runs completely locally."
)

# ========== LOAD MODELS ==========
print("Loading LLM (this may take a moment)...")
llm = Llama(
    model_path=LLM_MODEL_PATH,
    n_ctx=LLM_CONTEXT_SIZE,
    n_threads=LLM_THREADS,
    verbose=False
)
print("LLM loaded.")

print("Loading Whisper (small) for speech recognition...")
# Use "small" model – good balance of accuracy and speed
whisper_model = WhisperModel("small", device="cpu", compute_type="int8")
print("Whisper loaded.")

# ========== HELPER FUNCTIONS ==========

def record_audio(duration=RECORD_SECONDS, sr=SAMPLE_RATE):
    """Record audio from default mic and return as float32 numpy array."""
    print("\n🎤 Listening...")
    audio = sd.rec(
        int(duration * sr),
        samplerate=sr,
        channels=1,
        dtype='float32'
    )
    sd.wait()  # Wait for recording to finish
    # Check if there's actual speech (simple energy detection)
    rms = np.sqrt(np.mean(audio**2))
    if rms < SILENCE_THRESHOLD:
        print("(silent or too quiet)")
        return None
    print("✅ Captured.")
    return audio.flatten()

def transcribe(audio):
    """Transcribe audio array to text using faster-whisper."""
    if audio is None:
        return None
    # Resample to float32 just in case
    audio = audio.astype(np.float32)
    segments, _ = whisper_model.transcribe(audio, language="en")
    transcription = " ".join([seg.text for seg in segments]).strip()
    if transcription:
        print(f"📝 You said: {transcription}")
    return transcription

def llm_chat(user_text):
    """
    Generate a response from the LLM.
    If the input matches a project-intro trigger, return the predefined text.
    """
    # Simple trigger detection for project demonstration
    if any(phrase in user_text.lower() for phrase in [
        "about this project", "what is agenthydra",
        "tell me about the project", "project intro"
    ]):
        print("🤖 (project intro triggered)")
        return PROJECT_INTRO

    # Otherwise, produce a conversational reply
    prompt = f"""<|system|>
You are AgentHydra, a helpful, friendly AI assistant running locally on a Dell Vostro.
Answer concisely and warmly. Keep responses under three sentences where possible.</s>
<|user|>
{user_text}</s>
<|assistant|>
"""
    output = llm(
        prompt,
        max_tokens=150,
        temperature=0.7,
        top_p=0.9,
        stop=["</s>"]
    )
    reply = output["choices"][0]["text"].strip()
    return reply

# ========== MAIN LOOP ==========
def main():
    print("\n🚀 AgentHydra Voice Chat started. Speak after the prompt.")
    print('Try saying: "Tell me about this project"')
    print("Press Ctrl+C to exit.\n")

    try:
        while True:
            # Record and transcribe
            audio = record_audio()
            text = transcribe(audio)

            if text:
                # Generate reply
                response = llm_chat(text)
                print(f"🤖 {response}\n")
            else:
                print("(no speech detected)\n")

            # Small pause to avoid CPU spin
            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\n👋 Shutting down. Goodbye!")

if __name__ == "__main__":
    main()
