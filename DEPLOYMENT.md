# Deploying on Render (one free service: React UI + Python API)

1. Upload these changes to GitHub.
2. Render dashboard: New > Blueprint > select this repo.
3. When asked, enter `GEMINI_API_KEY`. Never commit it.
4. Wait for the build, then open the service URL.

Manual setup instead: Root Directory empty (repo root); build and start commands and
health path `/health` as in `render.yaml`; add the same environment variables.

## Verify
- `/health` shows `index_loaded: true`.
- Ask "What is the grace period for monthly premiums?" and check the answer cites sources.
- Ask "Who won the cricket world cup?" and check it abstains.

## Limits
- Free services sleep when idle; the first request is slow.
- Disk is ephemeral. The index is rebuilt on each deploy (uses a little Gemini quota), not on startup.
- Rate limit: 10 questions/min per IP, 30/min total.

## Redeploy and debugging
Pushing to the connected branch redeploys. Check the Logs tab:
- Build fails at `ingest`: missing or invalid `GEMINI_API_KEY`.
- `index_loaded: false`: the ingest step did not finish.
- Dependency errors: see the pip or npm lines in the build log.
- No open port: the start command must use `$PORT`.
- 502 on questions: check the model name and Gemini quota.

`server.ts` is only the old development server and is not used in production.
Use only public or synthetic documents, never real policyholder data.
