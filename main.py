"""
HelpAssist backend (FastAPI + Cloudflare Workers AI)

Install:  pip install fastapi "uvicorn[standard]" httpx python-multipart python-dotenv google-auth requests
Run:      uvicorn main:app --reload        (also serves index.html at http://localhost:8000)

Put these in a .env file next to this file (or in your host's environment):

  CF_ACCOUNT_ID=your_cloudflare_account_id
  CF_API_TOKEN=your_token_with_Workers_AI_permission

  # One model per task. Copy the names from Cloudflare's Workers AI model list.
  TEXT_MODEL=       # typed chat
  VOICE_MODEL=      # spoken chat (short, fast answers)
  VISION_MODEL=     # pictures and camera
  DOC_MODEL=        # explaining documents

  # Optional: a different model for one language, e.g. a model that is better at Bengali.
  # Pattern is <TASK>_MODEL_<LANG>. Missing ones fall back to the plain names above.
  TEXT_MODEL_BN=
  VOICE_MODEL_BN=
  VISION_MODEL_BN=
  DOC_MODEL_BN=

  # Your Firebase project id. When set, only signed-in users can use the AI.
  FIREBASE_PROJECT_ID=
  # Only needed if the page is hosted somewhere else (comma separated). Default: any.
  ALLOWED_ORIGINS=*
  ELEVENLABS_API_KEY=
  ELEVENLABS_VOICE_ID=JBFqnCBsd6RMkjVDRZzb
  ELEVENLABS_API_KEY=
  ELEVENLABS_VOICE_ID=JBFqnCBsd6RMkjVDRZzb
"""
import base64
import os
from pathlib import Path
from typing import Optional

import httpx
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, Response
from google.auth.transport import requests as g_requests
from google.oauth2 import id_token
from pydantic import BaseModel

load_dotenv()

ACCOUNT = os.environ.get("CF_ACCOUNT_ID", "")
TOKEN = os.environ.get("CF_API_TOKEN", "")
PROJECT = os.environ.get("FIREBASE_PROJECT_ID", "")
CF = f"https://api.cloudflare.com/client/v4/accounts/{ACCOUNT}/ai"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}
MAX_FILE = 10 * 1024 * 1024

LANGS = {"en": "English", "bn": "Bengali (বাংলা)", "hi": "Hindi (हिन्दी)"}

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("ALLOWED_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------- helpers ----------
def system_prompt(lang: str, spoken: bool = False) -> str:
    text = (
        "You are a patient, friendly assistant inside an accessibility app. Many users are blind, "
        "have low vision, or find reading hard. Use plain, simple words and short sentences. "
        "Do not use markdown, bullet symbols, tables or emoji. "
        f"Always reply in {LANGS.get(lang, 'English')}, using its own script, "
        "unless you are asked to read text out exactly as written."
    )
    if spoken:
        text += " Your answer will be spoken aloud, so use one to three short sentences."
    return text


def model_for(task: str, lang: str) -> str:
    name = os.environ.get(f"{task}_MODEL_{lang.upper()}") or os.environ.get(f"{task}_MODEL")
    if not name:
        raise HTTPException(500, f"{task}_MODEL is not set in the environment.")
    return name


def current_user(authorization: Optional[str] = Header(None)):
    if not PROJECT:  # no Firebase project set: open access (local testing only)
        return None
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Please sign in.")
    try:
        return id_token.verify_firebase_token(authorization[7:], g_requests.Request(), audience=PROJECT)
    except Exception:
        raise HTTPException(401, "Your session has expired. Please sign in again.")


def cf_error(data: dict) -> str:
    errors = data.get("errors") or []
    return errors[0].get("message", "AI request failed.") if errors else "AI request failed."


async def cf_run(model: str, payload: dict) -> dict:
    async with httpx.AsyncClient(timeout=90) as client:
        r = await client.post(f"{CF}/run/{model}", headers=HEADERS, json=payload)
    data = r.json()
    if not data.get("success"):
        raise HTTPException(502, cf_error(data))
    return data["result"]


async def run_chat(model: str, system: str, messages: list, max_tokens: int) -> str:
    out = await cf_run(model, {"messages": [{"role": "system", "content": system}] + messages, "max_tokens": max_tokens})
    return (out.get("response") or "").strip()


async def run_vision(model: str, system: str, image: str, task: str) -> str:
    payload = {
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": task}],
        "image": image,
        "max_tokens": 700,
    }
    try:
        out = await cf_run(model, payload)
    except HTTPException as e:
        # Llama vision needs a one-time license acceptance per account.
        if any(w in str(e.detail).lower() for w in ("agree", "license", "5016")):
            await cf_run(model, {"prompt": "agree"})
            out = await cf_run(model, payload)
        else:
            raise
    return (out.get("response") or "").strip()


async def extract_text(name: str, ctype: str, data: bytes) -> str:
    if ctype == "text/plain" or name.lower().endswith(".txt"):
        return data.decode("utf-8", errors="ignore")
    async with httpx.AsyncClient(timeout=90) as client:
        r = await client.post(f"{CF}/tomarkdown", headers=HEADERS, files={"files": (name, data, ctype or "application/octet-stream")})
    items = r.json().get("result") or []
    if not items or items[0].get("format") == "error":
        raise HTTPException(422, "I can't read this kind of file. Try a PDF, Word or text file.")
    return items[0].get("data", "")


class Msg(BaseModel):
    role: str
    content: str


class ChatIn(BaseModel):
    messages: list[Msg]
    lang: str = "en"


def clean(messages: list[Msg]) -> list:
    return [
        {"role": "user" if m.role == "user" else "assistant", "content": m.content[:4000]}
        for m in messages
        if m.content.strip()
    ][-12:]


# ---------- routes ----------
@app.post("/api/chat")  # typed text -> TEXT_MODEL
async def chat(body: ChatIn, user=Depends(current_user)):
    reply = await run_chat(model_for("TEXT", body.lang), system_prompt(body.lang), clean(body.messages), 600)
    return {"reply": reply}


@app.post("/api/voice-chat")  # spoken text (already transcribed in the browser) -> VOICE_MODEL
async def voice_chat(body: ChatIn, user=Depends(current_user)):
    reply = await run_chat(model_for("VOICE", body.lang), system_prompt(body.lang, True), clean(body.messages), 200)
    return {"reply": reply}


@app.post("/api/file")  # pictures -> VISION_MODEL, documents -> DOC_MODEL
async def file_task(
    file: UploadFile = File(...),
    task: str = Form(...),
    mode: str = Form("ask"),
    lang: str = Form("en"),
    user=Depends(current_user),
):
    data = await file.read()
    if len(data) > MAX_FILE:
        raise HTTPException(413, "That file is too big. Please use one under 10 MB.")
    ctype = file.content_type or ""

    if ctype.startswith("image/"):
        image = f"data:{ctype};base64,{base64.b64encode(data).decode()}"
        return {"reply": await run_vision(model_for("VISION", lang), system_prompt(lang), image, task[:500])}

    text = (await extract_text(file.filename or "file", ctype, data)).strip()
    if not text:
        raise HTTPException(422, "I could not find any text in that file.")
    if mode == "read":
        return {"reply": text[:12000]}
    prompt = f"{task[:500]}\n\nDocument:\n{text[:12000]}"
    return {"reply": await run_chat(model_for("DOC", lang), system_prompt(lang), [{"role": "user", "content": prompt}], 700)}



# ---------- secure ElevenLabs voice proxy ----------
ELEVENLABS_KEY = os.environ.get("ELEVENLABS_API_KEY", "")
ELEVENLABS_VOICE = os.environ.get("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")

@app.post("/api/transcribe")
async def transcribe_audio(file: UploadFile = File(...), lang: str = Form("en"), user=Depends(current_user)):
    if not ELEVENLABS_KEY:
        raise HTTPException(503, "Voice transcription is not configured yet.")
    data = await file.read()
    if len(data) > MAX_FILE:
        raise HTTPException(413, "Audio file is too large.")
    async with httpx.AsyncClient(timeout=90) as client:
        r = await client.post(
            "https://api.elevenlabs.io/v1/speech-to-text",
            headers={"xi-api-key": ELEVENLABS_KEY},
            files={"file": (file.filename or "speech.webm", data, file.content_type or "audio/webm")},
            data={"model_id": "scribe_v2", "language_code": {"en": "en", "hi": "hi", "bn": "bn"}.get(lang, "en")},
        )
    if r.status_code >= 400:
        raise HTTPException(502, "Speech transcription failed. Please try again.")
    return {"text": (r.json().get("text") or "").strip()}

@app.post("/api/speak")
async def speak_audio(body: dict, user=Depends(current_user)):
    if not ELEVENLABS_KEY:
        raise HTTPException(503, "Voice output is not configured yet.")
    spoken_text = str(body.get("text", ""))[:3000]
    model_id = str(body.get("model_id", "eleven_flash_v2_5"))
    if not spoken_text:
        raise HTTPException(400, "Text is required.")
    async with httpx.AsyncClient(timeout=90) as client:
        r = await client.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE}?output_format=mp3_44100_128",
            headers={"xi-api-key": ELEVENLABS_KEY, "Content-Type": "application/json"},
            json={"text": spoken_text, "model_id": model_id},
        )
    if r.status_code >= 400:
        raise HTTPException(502, "Speech generation failed. Please try again.")
    return Response(content=r.content, media_type="audio/mpeg")


# ---------- secure ElevenLabs voice proxy ----------
ELEVENLABS_KEY = os.environ.get("ELEVENLABS_API_KEY", "")
ELEVENLABS_VOICE = os.environ.get("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")

@app.post("/api/transcribe")
async def transcribe_audio(file: UploadFile = File(...), lang: str = Form("en"), user=Depends(current_user)):
    if not ELEVENLABS_KEY:
        raise HTTPException(503, "Voice transcription is not configured yet.")
    data = await file.read()
    if len(data) > MAX_FILE:
        raise HTTPException(413, "Audio file is too large.")
    async with httpx.AsyncClient(timeout=90) as client:
        r = await client.post(
            "https://api.elevenlabs.io/v1/speech-to-text",
            headers={"xi-api-key": ELEVENLABS_KEY},
            files={"file": (file.filename or "speech.webm", data, file.content_type or "audio/webm")},
            data={"model_id": "scribe_v2", "language_code": {"en": "en", "hi": "hi", "bn": "bn"}.get(lang, "en")},
        )
    if r.status_code >= 400:
        raise HTTPException(502, "Speech transcription failed. Please try again.")
    return {"text": (r.json().get("text") or "").strip()}

@app.post("/api/speak")
async def speak_audio(body: dict, user=Depends(current_user)):
    if not ELEVENLABS_KEY:
        raise HTTPException(503, "Voice output is not configured yet.")
    spoken_text = str(body.get("text", ""))[:3000]
    model_id = str(body.get("model_id", "eleven_flash_v2_5"))
    if not spoken_text:
        raise HTTPException(400, "Text is required.")
    async with httpx.AsyncClient(timeout=90) as client:
        r = await client.post(
            f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVENLABS_VOICE}?output_format=mp3_44100_128",
            headers={"xi-api-key": ELEVENLABS_KEY, "Content-Type": "application/json"},
            json={"text": spoken_text, "model_id": model_id},
        )
    if r.status_code >= 400:
        raise HTTPException(502, "Speech generation failed. Please try again.")
    return Response(content=r.content, media_type="audio/mpeg")

@app.get("/")
def home():
    return FileResponse(Path(__file__).with_name("index.html"))