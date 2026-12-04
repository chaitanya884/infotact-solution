import os
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = os.getenv("WORLDFORGE_DATA_DIR", "./data/episodes")
ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").split(",")
