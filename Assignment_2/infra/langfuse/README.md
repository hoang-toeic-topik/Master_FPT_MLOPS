# Langfuse for AgriVision A2: hosting options

Default: **Langfuse Cloud free tier**. Create a project at https://cloud.langfuse.com (EU) or https://us.cloud.langfuse.com (US),
create API keys, then put `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST` in `Assignment_2/.env` (git-ignored).
Verify: `uv run python scripts/check_langfuse.py --send-test-trace`. Only minimal, redacted demo data is sent
(see `src/observability/tracing.py::redact`). No video, images or credentials are sent.

## Optional: local self-host (only on a machine with enough resources)
Uses the official Docker Compose setup (https://langfuse.com/self-hosting/docker-compose). It runs
langfuse-web, langfuse-worker, Postgres, ClickHouse, Redis and MinIO.

Requirements (official guidance plus our caveats): at least **4 cores and 16 GiB RAM** for comfortable use, and 20+ GB of disk
for ClickHouse, Postgres and MinIO volumes. ClickHouse alone takes several GB of RAM. Docker plus Compose v2 are required. The laptop
(~5 GB free RAM) is **not** suitable. Do not run it during the A1 GPU benchmarks.

```bash
git clone https://github.com/langfuse/langfuse.git && cd langfuse
# EDIT every secret marked "# CHANGEME" in docker-compose.yml (NEXTAUTH_SECRET, SALT, ENCRYPTION_KEY,
# Postgres/ClickHouse/Redis/MinIO passwords) before the first start.
# Publish the web UI on port 3003 bound to localhost (the compose default is 3000):
#   services.langfuse-web.ports: ["127.0.0.1:3003:3000"]   and set NEXTAUTH_URL=http://localhost:3003
docker compose up -d
docker compose ps        # wait until langfuse-web logs "Ready"
# open http://localhost:3003 
# sign up, create org and project, then API keys -> .env: LANGFUSE_HOST=http://127.0.0.1:3003
docker compose down      # stop (add -v ONLY if you want to delete all trace data)
```
Do not expose port 3003 publicly. Use an SSH tunnel or a reverse proxy with TLS and auth.
Native "LLM-as-a-judge" online evaluators in the Langfuse UI need an LLM connection. This project
instead uses **application-side live evaluation** (`src/evaluation/live.py`), which works on Cloud and self-host alike.
