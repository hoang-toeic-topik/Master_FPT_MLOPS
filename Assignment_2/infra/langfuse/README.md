# Local Langfuse

Langfuse v4 on this machine, used to trace and score the agent. `docker-compose.yml` is a reduced copy of the
[official file](https://langfuse.com/self-hosting/docker-compose): no AI gateway, memory limits for a laptop, no start at boot,
usage telemetry off. Only the web UI is published, at `127.0.0.1:3003`.

```bash
cd Assignment_2
scripts/langfuse.sh up        # start and wait until it is ready
scripts/langfuse.sh status
scripts/langfuse.sh logs
scripts/langfuse.sh down      # stop; the traces are kept
make check-langfuse           # check the keys without printing them
```

`./start_all.sh` and `./stop_all.sh` in the repository root also start and stop it.

## Login and keys

The first `up` creates random secrets in `infra/langfuse/.env`. Sign in with `LANGFUSE_INIT_USER_EMAIL` and
`LANGFUSE_INIT_USER_PASSWORD` from that file. It also adds `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST` to
`Assignment_2/.env` if they are not set yet; restart the agent to use them. Both files are git-ignored. Sign-up is disabled.

Keep `infra/langfuse/.env`: the database volumes are tied to the passwords in it.

## Resources

Six containers (web, worker, Postgres, ClickHouse, Redis, MinIO) used about 1.5 GB RAM right after start. Skip them with
`NO_LANGFUSE=1 ./start_all.sh`; the agent then writes only to `reports/runtime/traces.jsonl`.

To delete all traces, remove the volumes. This cannot be undone:

```bash
docker compose -f infra/langfuse/docker-compose.yml --env-file infra/langfuse/.env down -v
```

## Langfuse Cloud instead

Create a project on https://cloud.langfuse.com, put its keys and host in `Assignment_2/.env`, and start with `NO_LANGFUSE=1`.
Inputs and outputs are redacted before they are sent (`src/observability/tracing.py`), but questions and answers do leave the machine.
