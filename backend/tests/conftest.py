"""Test setup — put the app on PYTHONPATH and provide safe defaults."""
import os
import sys
from pathlib import Path

# Keep heavy models from being loaded by accident in tests.
os.environ.setdefault("LLM_PROVIDER", "groq")
os.environ.setdefault("GROQ_API_KEY", "test-key-not-used")
os.environ.setdefault("CHROMA_HOST", "localhost")
os.environ.setdefault("CHROMA_PORT", "0")  # our config treats port=0 as embedded mode

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
