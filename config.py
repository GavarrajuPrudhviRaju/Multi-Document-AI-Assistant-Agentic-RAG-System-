from pathlib import Path

from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parent

# Load local environment variables before LangChain/OpenAI clients are created.
load_dotenv(ROOT_DIR / ".env")
