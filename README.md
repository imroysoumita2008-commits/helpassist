# HelpAssist

Accessible chat and voice assistant with Firebase Authentication/Firestore/Storage, Cloudflare Workers AI, and optional ElevenLabs speech services.

## Local run

```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

Open http://127.0.0.1:8000.

## Deployment

Deploy this repository as a Vercel FastAPI project. Add the variables listed in `.env.example` in Vercel Project Settings → Environment Variables. Never commit `.env` or API tokens.
