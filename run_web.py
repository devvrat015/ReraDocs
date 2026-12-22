"""Entry point: python run_web.py — starts the local Flask UI on http://127.0.0.1:5000"""
from web.app import app

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
