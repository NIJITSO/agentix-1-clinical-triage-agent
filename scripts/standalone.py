"""Install, run, and back up the standalone Agentix workstation."""

import argparse
from contextlib import closing, contextmanager
import os
from pathlib import Path
import secrets
import shutil
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import venv


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
DEFAULT_INSTANCE = (
    HERE if (HERE / "runtime").is_dir()
    else Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local" / "share")) / "Agentix"
)
BACKUP_FORMAT = "agentix-standalone-v1\n"


@contextmanager
def instance_lock(instance):
    """Keep startup and offline maintenance mutually exclusive."""
    instance.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (instance / ".lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("The Agentix instance is busy. Stop it before maintenance.") from exc
        yield


def installed_python(instance):
    return instance / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def install(instance, provider):
    if not (SOURCE / "backend" / "requirements.txt").is_file():
        raise ValueError("Run install from the Agentix source checkout.")
    if (instance / "runtime").exists():
        raise ValueError("This instance already has an installed release. Choose a new instance directory.")
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if npm is None:
        raise ValueError("Node.js with npm is needed to build the workstation.")
    python = installed_python(instance)
    if not python.is_file():
        venv.EnvBuilder(with_pip=True).create(instance / ".venv")
    subprocess.run([str(python), "-m", "pip", "install", "-r",
                    str(SOURCE / "backend" / "requirements.txt")], check=True)
    subprocess.run([str(python), "-m", "pip", "check"], check=True)
    with TemporaryDirectory(dir=instance) as stage:
        stage = Path(stage)
        frontend = stage / "frontend"
        shutil.copytree(
            SOURCE / "frontend", frontend,
            ignore=shutil.ignore_patterns("node_modules", "dist", "*.tsbuildinfo", ".env*"),
        )
        subprocess.run([npm, "ci"], cwd=frontend, check=True)
        subprocess.run([npm, "run", "build"], cwd=frontend, check=True)
        runtime = stage / "runtime"
        runtime.mkdir()
        shutil.copytree(SOURCE / "backend" / "app", runtime / "app",
                        ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy2(SOURCE / "backend" / "mcp_server.py", runtime)
        (frontend / "dist").rename(runtime / "web")
        shutil.copytree(
            SOURCE / "knowledge_base", runtime / "protocols",
            ignore=shutil.ignore_patterns("pending_review", "*.tmp"),
        )
        config = instance / ".env"
        if not config.exists():
            model = "gpt-4.1-mini-2025-04-14" if provider == "openai" else "qwen3:1.7b"
            fd = os.open(config, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                file.write(
                    f"AGENTIX_LLM_PROVIDER={provider}\nAGENTIX_LLM_MODEL={model}\n"
                    f"AGENTIX_CLINICIAN_TOKENS={secrets.token_urlsafe(32)}:clinician:emergency_physician\n"
                )
        shutil.copy2(__file__, instance / "agentix.py")
        runtime.rename(instance / "runtime")
    print(f"Installed Agentix in {instance}. Configuration and clinician token: {instance / '.env'}")


def copy_data(source, destination):
    """Copy persisted app state, including committed SQLite WAL transactions."""
    database = source / "agentix.db"
    if not database.is_file():
        raise ValueError("There is no initialized Agentix database at the source.")
    destination.mkdir(mode=0o700)
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as original:
        with closing(sqlite3.connect(destination / database.name)) as copied:
            original.backup(copied)
            if copied.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                raise ValueError("The database copy failed SQLite integrity checks.")
    for folder in ("uploads", "knowledge_base"):
        shutil.copytree(source / folder, destination / folder)


def transfer(instance, location, *, restore):
    data = instance / "data"
    if location == instance or location.is_relative_to(instance):
        raise ValueError("Choose a backup directory outside the Agentix instance.")
    if restore:
        if (location / "format.txt").read_text(encoding="utf-8") != BACKUP_FORMAT:
            raise ValueError("Unsupported Agentix backup format.")
        source, destination = location / "data", data
    else:
        source, destination = data, location
    if destination.exists():
        raise ValueError(f"Destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with TemporaryDirectory(dir=destination.parent) as stage:
        payload = Path(stage) / "snapshot"
        if restore:
            copy_data(source, payload)
        else:
            payload.mkdir(mode=0o700)
            copy_data(source, payload / "data")
            (payload / "format.txt").write_text(BACKUP_FORMAT, encoding="utf-8")
        payload.rename(destination)
    print(f"{'Restored to' if restore else 'Backup created at'} {destination}")


def run_installed(instance, command, port):
    runtime = instance / "runtime"
    if not (runtime / "web" / "index.html").is_file():
        raise ValueError("Run install before starting this instance.")
    data = instance / "data"
    os.environ.update(
        AGENTIX_ENV_FILE=str(instance / ".env"),
        AGENTIX_DATABASE_URL=f"sqlite+aiosqlite:///{(data / 'agentix.db').as_posix()}",
        AGENTIX_KNOWLEDGE_BASE_DIR=str(data / "knowledge_base"),
        AGENTIX_UPLOAD_DIR=str(data / "uploads"),
        AGENTIX_FRONTEND_DIST=str(runtime / "web"),
        AGENTIX_DEMO_ENABLED="false",
        AGENTIX_REQUIRE_AUTH_HEADERS="true",
        AGENTIX_REQUIRE_LLM_PLANNER="true",
        AGENTIX_AGENT_MODE="agent",
    )
    os.environ.setdefault("AGENTIX_ENABLE_IMAGING_MODELS", "false")
    sys.path.insert(0, str(runtime))

    from app.config import settings
    from app.safety.auth import parse_clinician_tokens
    from app.safety.audit import verify_clinical_role

    if settings.llm_provider not in {"ollama", "openai"}:
        raise ValueError("Choose ollama or openai as the standalone LLM provider.")
    if settings.llm_provider == "openai" and not (settings.openai_api_key or os.getenv("OPENAI_API_KEY")):
        raise ValueError("Set AGENTIX_OPENAI_API_KEY in the instance .env or the process environment.")
    if command == "check-llm":
        import asyncio

        from app.services.llm_service import PlannerUnavailable, llm_service

        try:
            step = asyncio.run(llm_service.decide_next_step(
                system_prompt="Select the available tool for this synthetic connectivity check.",
                observations={"input": "Synthetic connectivity check"},
                options={"actions": ["run_tool"], "tools": ["medical_nlp_extractor"], "questions": []},
            ))
        except PlannerUnavailable as exc:
            import httpx

            cause = exc.__cause__
            detail = f"HTTP {cause.response.status_code}" if isinstance(cause, httpx.HTTPStatusError) else type(cause).__name__
            raise ValueError(f"{settings.llm_provider} rejected the planner check ({detail}).") from None
        print(f"{step['mode']} / {step['model']} selected {step['tool']}.")
        return

    identities = parse_clinician_tokens(settings.clinician_tokens).values()
    if not any(verify_clinical_role(identity.role) for identity in identities):
        raise ValueError("Configure a valid clinician token in the instance .env.")
    if not data.exists():
        with TemporaryDirectory(dir=instance) as stage:
            seed = Path(stage) / "data"
            seed.mkdir(mode=0o700)
            shutil.copytree(runtime / "protocols", seed / "knowledge_base")
            (seed / "uploads").mkdir()
            seed.rename(data)

    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=port, workers=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance", type=Path, default=DEFAULT_INSTANCE)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("install").add_argument("--provider", choices=("ollama", "openai"), default="ollama")
    sub.add_parser("start").add_argument("--port", type=int, default=8184)
    sub.add_parser("check-llm")
    sub.add_parser("backup").add_argument("location", type=Path)
    sub.add_parser("restore").add_argument("location", type=Path)
    args = parser.parse_args()
    instance = args.instance.resolve()
    try:
        if args.command in {"start", "check-llm"} and Path(sys.prefix).resolve() != instance / ".venv":
            python = installed_python(instance)
            if not python.is_file():
                raise ValueError("Run install first.")
            return subprocess.call([str(python), str(Path(__file__).resolve()), *sys.argv[1:]])
        with instance_lock(instance):
            if args.command == "install":
                install(instance, args.provider)
            elif args.command in {"backup", "restore"}:
                transfer(instance, args.location.resolve(), restore=args.command == "restore")
            else:
                run_installed(instance, args.command, getattr(args, "port", 8184))
    except (ValueError, OSError, sqlite3.Error, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Agentix: {exc}\n")
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
