import os
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = os.getenv("WORLDFORGE_DATA_DIR", "./data/episodes")
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
    ).split(",")
    if origin.strip()
]
