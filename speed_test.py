"""Measure how fast each Gemini model answers right now (run: python speed_test.py)."""
import time
import tomllib

from google import genai
from google.genai import types

with open(".streamlit/secrets.toml", "rb") as f:
    key = tomllib.load(f)["GEMINI_API_KEY"]
client = genai.Client(api_key=key)

for model in ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"]:
    start = time.time()
    try:
        r = client.models.generate_content(
            model=model, contents="Say OK.",
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_level="low")))
        print(f"{model:<24} {time.time() - start:5.1f} s   answer: {r.text.strip()[:20]}")
    except Exception as e:
        print(f"{model:<24} {time.time() - start:5.1f} s   ERROR: {str(e)[:80]}")
