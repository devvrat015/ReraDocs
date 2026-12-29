"""Entry point: python run_web.py — starts the local FastAPI UI on http://127.0.0.1:5000"""
from dotenv import load_dotenv
import uvicorn

if __name__ == "__main__":
    load_dotenv()  # picks up OPENAI_API_KEY / CHATBOT_MODEL from .env, if present
    uvicorn.run("web.app:app", host="127.0.0.1", port=5000, reload=False)
