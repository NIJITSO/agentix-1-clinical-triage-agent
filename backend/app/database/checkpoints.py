"""Lifecycle for the persistent LangGraph checkpoint store."""

from contextlib import asynccontextmanager

import aiosqlite
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from app.database import connection
from app.models.triage import SafetyStatus, ToolExecutionRecord, ValidationStatus


@asynccontextmanager
async def open_checkpoint_store():
    url = connection.engine.url
    allowed = [SafetyStatus, ToolExecutionRecord, ValidationStatus]
    serializer = JsonPlusSerializer(
        allowed_msgpack_modules=allowed,
        allowed_json_modules=[(cls.__module__, cls.__name__) for cls in allowed],
    )
    if url.get_backend_name() == "sqlite":
        async with aiosqlite.connect(url.database or ":memory:", timeout=15) as db:
            saver = AsyncSqliteSaver(db, serde=serializer)
            await saver.setup()
            yield saver
    else:
        dsn = url.set(drivername="postgresql").render_as_string(hide_password=False)
        async with AsyncPostgresSaver.from_conn_string(dsn, serde=serializer) as saver:
            await saver.setup()
            yield saver
