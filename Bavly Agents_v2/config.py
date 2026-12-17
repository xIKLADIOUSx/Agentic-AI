import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
MODEL = os.getenv("LLM_MODEL")
BASE_URL = os.getenv("LLM_BASE_URL")

for name, value in (("NVIDIA_API_KEY", NVIDIA_API_KEY), ("LLM_MODEL", MODEL), ("LLM_BASE_URL", BASE_URL)):
    if not value or not value.strip():
        raise ValueError(f"Missing required environment variable: {name}")
