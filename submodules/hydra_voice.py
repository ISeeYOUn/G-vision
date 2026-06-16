#!/usr/bin/env python3
"""
Hydra Voice Chat – Boot animation + themed CLI chat interface.
- Robot assembly boot
- Rich‑styled live chat panel with conversation log, header, and status
"""

import time
import curses
import numpy as np
import sounddevice as sd

from faster_whisper import WhisperModel
from llama_cpp import Llama
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.layout import Layout
from rich.live import Live
from rich import box
from esp32_controller import ESP32Controller

# ========== CONFIGURATION ==========
LLM_MODEL_PATH = "/home/g-vision-ecosystem/Documents/AgentHydra/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf"
SAMPLE_RATE = 16000
RECORD_SECONDS = 5
SILENCE_THRESHOLD = 0.01
LLM_CONTEXT_SIZE = 2048
LLM_THREADS = 6

PROJECT_INTRO = (
    "AgentHydra is an on‑device, multi‑modal AI assistant designed to run offline "
    "on modest hardware. It can hold fluent conversations, handle voice input, "
    "process images, and control external devices over the network. "
    "Built using Python, llama.cpp, and open‑source models, it respects privacy "
    "and runs completely locally."
)

# ========== ROBOT ASSEMBLY FRAMES ==========
ROBOT_PARTS = [
    r"""      
      
      
      
      
    [/]  
   /|_|\ 
    [_]  
""",
    r"""      
      
     [_]  
    [/|]  
    [/]  
   /|_|\ 
    [_]  
""",
    r"""      
     _   
    ["]  
    [_]  
   [/|]  
   [/]  
  /|_|\ 
   [_]  
""",
    r"""     
    ___  
   [_]  
   ["]  
   [_]  
  [/|]  
  [/]  
 /|_|\ 
  [_]  
""",
    r"""   ___
  |___|
   [_]  
   ["]  
   [_]  
  [/|]  
  [/]  
 /|_|\ 
  [_]  
""",
    r"""   ___
  | H |
  | Y |
  | D |
  | R |
  | A |
  | S |
  |___|
   [_]  
   ["]  
   [_]  
  [/|]  
  [/]  
 /|_|\ 
  [_]  
"""
]

# ========== BOOT ANIMATION (curses) ==========
def animate_boot(stdscr):
    """Run the robot assembly animation. Returns when user presses Enter."""
    curses.curs_set(0)
    stdscr.nodelay(True)
    stdscr.clear()
    curses.init_pair(2, curses.COLOR_WHITE, curses.COLOR_BLACK)

    title = "H Y D R A S"
    height, width = stdscr.getmaxyx()
    title_x = width // 2 - len(title) // 2
    stdscr.addstr(1, title_x, title, curses.color_pair(2) | curses.A_BOLD)

    robot_x = width - 20
    robot_y = 3

    for frame in ROBOT_PARTS:
        lines = frame.split('\n')
        for j, line in enumerate(lines):
            try:
                stdscr.addstr(robot_y + j, robot_x, line, curses.color_pair(2))
            except curses.error:
                pass
        stdscr.refresh()
        time.sleep(1.2)
        key = stdscr.getch()
        if key in (ord(' '), 10):
            break

    msg = "[ Press Enter to start voice chat ]"
    msg_x = width // 2 - len(msg) // 2
    try:
        stdscr.addstr(height - 2, msg_x, msg, curses.color_pair(2) | curses.A_BLINK)
    except curses.error:
        pass
    stdscr.refresh()

    while True:
        key = stdscr.getch()
        if key == 10 or key == ord(' '):
            break
        time.sleep(0.1)

# ========== AUDIO & LLM FUNCTIONS ==========
def record_audio(duration=RECORD_SECONDS, sr=SAMPLE_RATE):
    audio = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype='float32')
    sd.wait()
    rms = np.sqrt(np.mean(audio**2))
    if rms < SILENCE_THRESHOLD:
        return None
    return audio.flatten()

def transcribe(audio, whisper_model):
    if audio is None:
        return None
    audio = audio.astype(np.float32)
    segments, _ = whisper_model.transcribe(audio, language="en")
    transcription = " ".join([seg.text for seg in segments]).strip()
    return transcription

def llm_chat(user_text, llm):
    if any(phrase in user_text.lower() for phrase in [
        "about this project", "what is agenthydra",
        "tell me about the project", "project intro"
    ]):
        return PROJECT_INTRO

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
    return output["choices"][0]["text"].strip()

# ========== THEMED CLI CHAT INTERFACE ==========
def voice_chat_cli():
    """Run voice chat within a persistent, styled Rich layout."""
    console = Console()
    console.clear()

    # Conversation log (stores lines that we will display in a panel)
    conversation = []
    status_text = ""

    def draw_interface():
        """Print the whole interface: header, conversation panel, status bar."""
        layout = Layout()
        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="body", ratio=1),
            Layout(name="footer", size=3),
        )
        # Header
        layout["header"].update(
            Panel(Text("H Y D R A S   V O I C E   C H A T", justify="center", style="bold white on blue"),
                  border_style="blue", box=box.ROUNDED)
        )
        # Conversation panel
        conv_text = "\n".join(conversation[-20:]) or "[dim]Waiting for first word…[/dim]"
        layout["body"].update(
            Panel(Text.from_markup(conv_text), title="📜 Conversation", border_style="blue",
                  box=box.ROUNDED)
        )
        # Footer (status)
        layout["footer"].update(
            Panel(Text.from_markup(status_text or "Idle"), border_style="blue", box=box.ROUNDED)
        )
        console.print(layout, width=console.width)

    # Load models (show progress in status)
    status_text = "[bold yellow]Loading LLM...[/bold yellow]"
    draw_interface()
    llm = Llama(model_path=LLM_MODEL_PATH, n_ctx=LLM_CONTEXT_SIZE, n_threads=LLM_THREADS, verbose=False)

    status_text = "[bold yellow]Loading Whisper (small)...[/bold yellow]"
    draw_interface()
    whisper_model = WhisperModel("small", device="cpu", compute_type="int8")

    status_text = "[bold green]✅ Ready. Speak now.[/bold green]"
    draw_interface()
    # Create ESP32 controller
    controller = ESP32Controller()

    try:
        while True:
            # --- Record ---
            status_text = "[bold magenta]🎤 Listening... (speak now)[/bold magenta]"
            draw_interface()
            audio = record_audio()
            if audio is None:
                status_text = "[dim]Silent – listening again…[/dim]"
                draw_interface()
                time.sleep(0.5)
                continue

            # --- Transcribe ---
            status_text = "[bold cyan]📝 Transcribing...[/bold cyan]"
            draw_interface()
            text = transcribe(audio, whisper_model)
            if not text:
                status_text = "[dim]No speech recognised.[/dim]"
                draw_interface()
                time.sleep(0.5)
                continue

            # --- 1. Try device command first ---
            action_result = controller.execute(text)
            if action_result:
                conversation.append(f"[bold yellow]You:[/bold yellow] {text}")
                conversation.append(f"[bold green]Hydra:[/bold green] {action_result}")
                status_text = f"[bold green]✅ {action_result}[/bold green]"
                draw_interface()
                time.sleep(2)
                continue

            # --- 2. No device command → use LLM chat ---
            conversation.append(f"[bold yellow]You:[/bold yellow] {text}")
            status_text = "[bold blue]🤖 Thinking...[/bold blue]"
            draw_interface()
            reply = llm_chat(text, llm)
            conversation.append(f"[bold cyan]Hydra:[/bold cyan] {reply}")

            status_text = f"[bold green]✅ Response ready.[/bold green]"
            draw_interface()

            time.sleep(1)  # small breather before next listening

    except KeyboardInterrupt:
        status_text = "[bold red]🛑 Shutdown requested...[/bold red]"
        draw_interface()
        time.sleep(0.5)
        console.print("[bold red]👋 Goodbye![/bold red]")

# ========== MAIN ==========
def main():
    curses.wrapper(animate_boot)   # Boot animation
    voice_chat_cli()               # Themed voice chat

if __name__ == "__main__":
    main()
