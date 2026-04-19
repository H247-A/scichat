# Deployment

The project is designed to deploy for free:

- **Frontend** → Vercel (free hobby tier)
- **Backend** → Render or Fly.io (free tier, cold starts on first request)
- **ChromaDB** → runs inside the backend container with a persistent volume

## Deploy the backend on Render

1. Push this repo to GitHub.
2. Sign up at [render.com](https://render.com).
3. **New → Web Service → connect your repo**.
4. Settings:
   - **Root directory:** `backend`
   - **Runtime:** Docker
   - **Dockerfile path:** `Dockerfile`
   - **Health check path:** `/health`
   - **Plan:** Free
5. Environment variables (from `.env.example`):
   - `GROQ_API_KEY` → your key
   - `LLM_PROVIDER` → `groq`
   - `CHROMA_HOST` → `localhost`
   - `CHROMA_PORT` → `0`  (embedded mode — no separate chroma container on free tier)
6. **Add a persistent disk** at `/app/data` (1 GB is fine).
7. Deploy. First boot takes ~5 minutes (building + downloading models).

Render's free tier sleeps after 15 minutes of inactivity. First request after sleep takes 30-60s to wake. For a portfolio demo that's acceptable; for anything else, upgrade to Starter ($7/month).

## Deploy the frontend on Vercel

1. Sign up at [vercel.com](https://vercel.com).
2. **Import the repo**.
3. Settings:
   - **Root directory:** `frontend`
   - **Framework preset:** Next.js (autodetected)
4. Environment variable:
   - `NEXT_PUBLIC_API_URL` → your Render backend URL (e.g. `https://scichat-backend.onrender.com`)
5. Deploy.

Vercel auto-redeploys on every push to `main`.

## Post-deployment

- Set tighter CORS in `backend/app/main.py` — replace `allow_origins=["*"]` with your Vercel domain.
- Wire the "GitHub →" link in `frontend/app/page.tsx` to your actual repo.

## Run entirely locally (no cloud)

If you'd rather not deal with free-tier limits:

```bash
cp .env.example .env
# paste GROQ_API_KEY
make up
open http://localhost:3000
```

The full stack runs on your laptop — Kafka-less (we're using Chroma for storage, not streams), containerized, self-contained.
