#!/bin/bash
# GencoCode v5 - Setup script
# Creates venv and installs dependencies with CUDA support

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV_DIR="$SCRIPT_DIR/venv"

echo "=== GencoCode v5 Setup ==="
echo "Directory: $SCRIPT_DIR"

# Create venv if it doesn't exist
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment..."
    python3 -m venv "$VENV_DIR"
else
    echo "Virtual environment already exists."
fi

# Activate
source "$VENV_DIR/bin/activate"

# Upgrade pip
pip install --upgrade pip

# Install llama-cpp-python with CUDA support
echo "Installing llama-cpp-python with CUDA..."
CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python --force-reinstall --no-cache-dir

# Install other dependencies
echo "Installing dependencies..."
pip install chromadb sentence-transformers rich prompt_toolkit

# Create required directories
mkdir -p "$SCRIPT_DIR/sessions"
mkdir -p "$SCRIPT_DIR/workspace"

echo ""
echo "=== Setup complete ==="
echo "Activate:  source $VENV_DIR/bin/activate"
echo "Run:       python $SCRIPT_DIR/genco.py"
