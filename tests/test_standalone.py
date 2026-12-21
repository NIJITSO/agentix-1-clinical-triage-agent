import sqlite3
from contextlib import closing

import pytest

from scripts.standalone import transfer


def test_backup_restores_committed_wal_and_files_into_a_new_instance(tmp_path):
    source = tmp_path / "active workstation"
    source.mkdir()
    (source / ".env").write_text("AGENTIX_OPENAI_API_KEY=example-secret", encoding="utf-8")
    data = source / "data"
    uploads = data / "uploads"
    uploads.mkdir(parents=True)
    (uploads / "example.txt").write_bytes(b"synthetic source document")
    knowledge = data / "knowledge_base"
    knowledge.mkdir()
    (knowledge / "protocol.json").write_bytes(b'{"approval_status": "approved_protocol"}')

    backup = tmp_path / "backup"
    database = data / "agentix.db"
    with closing(sqlite3.connect(database)) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("CREATE TABLE checkpoints (id TEXT)")
        db.execute("INSERT INTO checkpoints VALUES ('pending review')")
        db.commit()
        assert database.with_suffix(".db-wal").stat().st_size
        transfer(source, backup, restore=False)

    restored = tmp_path / "new workstation"
    transfer(restored, backup, restore=True)
    with closing(sqlite3.connect(restored / "data" / database.name)) as db:
        assert db.execute("SELECT id FROM checkpoints").fetchall() == [("pending review",)]
    for file in (uploads / "example.txt", knowledge / "protocol.json"):
        assert (restored / "data" / file.relative_to(data)).read_bytes() == file.read_bytes()
    assert not (backup / ".env").exists()
    assert not (restored / ".env").exists()
    with pytest.raises(ValueError, match="already exists"):
        transfer(restored, backup, restore=True)


def test_restore_rejects_incomplete_backup_without_creating_live_data(tmp_path):
    backup = tmp_path / "backup"
    backup.mkdir()
    (backup / "format.txt").write_text("agentix-standalone-v1\n", encoding="utf-8")
    restored = tmp_path / "restored"
    with pytest.raises(ValueError, match="no initialized Agentix database"):
        transfer(restored, backup, restore=True)
    assert not (restored / "data").exists()
