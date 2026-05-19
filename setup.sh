#!/bin/bash
set -e

echo "=== Seamless Voice Agent Setup ==="

# Check for portaudio (required by PyAudio for local audio)
if ! brew list portaudio &>/dev/null; then
    echo "Installing portaudio (required for microphone access)..."
    brew install portaudio
fi

# Create venv if not exists
if [ ! -d ".venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv .venv
fi

echo "Activating virtual environment..."
source .venv/bin/activate

echo "Installing dependencies..."
pip install -r requirements.txt

# Verify ollama is running
if ! curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo ""
    echo "WARNING: Ollama doesn't appear to be running."
    echo "Start it with: ollama serve"
    echo "Then pull the model: ollama pull qwen3:8b"
fi

echo ""
echo "=== Setup complete ==="
echo "To run the agent:"
echo "  source .venv/bin/activate"
echo "  python agent.py"
echo ""
echo "Wake phrase: \"hello\""
echo "Conversation mode: \"conversation mode\""
echo "Screen trigger: \"look at my screen\""
