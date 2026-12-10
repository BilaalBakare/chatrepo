import asyncio
import logging
import os
import re
import shutil
import subprocess
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path


import json
from fastapi.responses import StreamingResponse
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field

load_dotenv()

from chatrepo.chatbot import ask, build_agent, stream_ask
from chatrepo.overview import build_context, generate_overview

log = logging.getLogger("chatrepo")

CACHE_DIR = Path("cache/repos").resolve()
CACHE_DIR.mkdir(parents=True, exist_ok=True)
MAX_REPO_MB = 150
CLONE_TIMEOUT = 120

GITHUB_LINK = re.compile(
    r"^https://github\.com/(?P<owner>[A-Za-z0-9][A-Za-z0-9-]{0,38})"
    r"/(?P<name>[A-Za-z0-9_.-]{1,100})(?:/.*)?$"
)


# ---------- validation, cloning ----------
def parse_link(link: str) -> tuple[str, str]:
    """(Reuse your inspector's version if you kept one.)"""
    m = GITHUB_LINK.match(link.strip())
    if not m:
        raise ValueError("Please give a link like https://github.com/owner/repo")
    owner, name = m["owner"], m["name"].removesuffix(".git")
    if name in {"", ".", ".."}:
        raise ValueError("Invalid repository name")
    return owner, name


def _dir_mb(path: Path) -> float:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.is_symlink()) / 1_000_000


def _clone_snapshot(owner: str, name: str, dest: Path) -> None:
    """Blocking: shallow clone, strip .git and symlinks, size-check, then rename into place."""
    tmp = dest.with_name(dest.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ALLOW_PROTOCOL": "https"}
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", "--single-branch", "--no-tags", "--",
             f"https://github.com/{owner}/{name}.git", str(tmp)],
            check=True, capture_output=True, timeout=CLONE_TIMEOUT, env=env,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeError("Could not clone that repository (missing, private, or too slow).") from e
    shutil.rmtree(tmp / ".git", ignore_errors=True)
    for p in tmp.rglob("*"):
        if p.is_symlink():
            p.unlink()
    if _dir_mb(tmp) > MAX_REPO_MB:
        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeError(f"That repository is larger than {MAX_REPO_MB} MB.")
    tmp.rename(dest)


# ---------- rate limiting (in memory, per client address) ----------
class RateLimiter:
    def __init__(self, limit: int, window_seconds: float):
        self.limit, self.window = limit, window_seconds
        self.hits: dict[str, deque] = defaultdict(deque)

    def check(self, key: str) -> None:
        now = time.monotonic()
        q = self.hits[key]
        while q and now - q[0] > self.window:
            q.popleft()
        if len(q) >= self.limit:
            raise HTTPException(429, "Too many requests. Please wait a little and try again.")
        q.append(now)


analyze_limit = RateLimiter(limit=5, window_seconds=3600)
chat_limit = RateLimiter(limit=20, window_seconds=60)


def client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


# ---------- shared state ----------
repos: dict[str, dict] = {}                         # repo_id -> overview and snapshot info
agents: dict[str, object] = {}                      # repo_id -> agent
locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
checkpointer = InMemorySaver()                      # one store, thread ids keep conversations apart


async def get_or_create_repo(url: str) -> dict:
    owner, name = parse_link(url)
    repo_id = f"{owner}__{name}".lower()
    repo_url = f"https://github.com/{owner}/{name}"
    async with locks[repo_id]:
        if repo_id in repos:
            return repos[repo_id]
        root = CACHE_DIR / repo_id
        if not root.exists():
            await asyncio.to_thread(_clone_snapshot, owner, name, root)
        overview, stats = await generate_overview(repo_url)
        repos[repo_id] = {
            "repo_id": repo_id,
            "name": f"{owner}/{name}",
            "root": root,
            "overview": overview,
            "stats": stats,
        }
        return repos[repo_id]


async def get_agent(repo: dict):
    async with locks[repo["repo_id"]]:
        if repo["repo_id"] not in agents:
            agents[repo["repo_id"]] = await build_agent(repo["name"], repo["root"], checkpointer)
        return agents[repo["repo_id"]]


# ---------- API ----------
class AnalyzeIn(BaseModel):
    url: str = Field(max_length=300)


class ChatIn(BaseModel):
    repo_id: str = Field(max_length=200)
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


app = FastAPI(title="chatrepo")

origins = [o.strip() for o in os.environ.get("CORS_ORIGINS", "").split(",") if o.strip()]
if origins:                                         # only needed if the frontend is served elsewhere
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])


@app.get("/api/health")
async def health():
    return {"ok": True}


@app.post("/api/analyze")
async def analyze(body: AnalyzeIn, request: Request):
    analyze_limit.check(client_ip(request))
    try:
        repo = await get_or_create_repo(body.url)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except RuntimeError as e:
        raise HTTPException(502, str(e))
    except Exception:
        log.exception("analysis failed")
        raise HTTPException(500, "Something went wrong while analysing this repository.")
    return {"repo_id": repo["repo_id"], "name": repo["name"], "overview": repo["overview"]}


@app.get("/api/repos/{repo_id}")
async def get_repo(repo_id: str):
    repo = repos.get(repo_id)
    if repo is None:
        raise HTTPException(404, "Unknown repository. Analyse it first.")
    return {"repo_id": repo_id, "name": repo["name"], "overview": repo["overview"]}


@app.post("/api/chat")
async def chat(body: ChatIn, request: Request):
    chat_limit.check(client_ip(request))
    repo = repos.get(body.repo_id)
    if repo is None:
        raise HTTPException(404, "Unknown repository. Analyse it first.")
    session_id = body.session_id or uuid.uuid4().hex
    thread_id = f"{body.repo_id}:{session_id}"

    async def event_stream():
        try:
            agent = await get_agent(repo)
            async for delta in stream_ask(agent, body.message, thread_id=thread_id):
                yield json.dumps({"type": "token", "text": delta}) + "\n"
            yield json.dumps({"type": "done", "session_id": session_id}) + "\n"
        except Exception:
            log.exception("chat failed")
            yield json.dumps({"type": "error", "message": "The assistant hit an error. Please try again."}) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


# serve the frontend from the same process; must be registered LAST, after the API routes
FRONTEND = Path(__file__).parent / "frontend"
if FRONTEND.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")