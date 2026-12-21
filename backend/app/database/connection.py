"""SQLAlchemy async database connection and ORM schema."""

from datetime import datetime, timezone
from typing import AsyncGenerator

from sqlalchemy import Column, DateTime, ForeignKey, String, Text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, relationship

from app.config import settings


class Base(DeclarativeBase):
    pass


class EncounterRecordORM(Base):
    """Persistent patient triage encounter, report, and validation state."""

    __tablename__ = "encounters"

    encounter_id = Column(String(64), primary_key=True, index=True)
    patient_id = Column(String(64), index=True, nullable=False)
    intake_json = Column(Text, nullable=False)
    report_json = Column(Text, nullable=True)
    tool_trace_json = Column(Text, nullable=True)
    safety_status = Column(String(64), nullable=False, default="routine")
    validation_status = Column(String(64), nullable=False, default="pending_human_review")
    human_decision_json = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    updated_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)
    triage_completion: Mapped["TriageCompletionORM | None"] = relationship(lazy="raise")


class TriageCompletionORM(Base):
    """Queue disposition kept separately from the clinical encounter and report."""

    __tablename__ = "triage_completions"

    encounter_id = Column(String(64), ForeignKey("encounters.encounter_id"), primary_key=True)
    completed_by = Column(String(64), nullable=False)
    completed_at = Column(DateTime(timezone=True), nullable=False)


class AuditLogORM(Base):
    """Persistent database audit trail for access and clinical validation actions."""

    __tablename__ = "audit_logs"

    audit_id = Column(String(64), primary_key=True)
    encounter_id = Column(String(64), index=True, nullable=False)
    patient_id = Column(String(64), index=True, nullable=False)
    actor_id = Column(String(64), nullable=False)
    actor_role = Column(String(64), nullable=False)
    event_type = Column(String(64), nullable=False)
    details_json = Column(Text, nullable=False)
    timestamp = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)


class AlertHandoffORM(Base):
    """Clinician ownership of a persisted escalation."""

    __tablename__ = "alert_handoffs"

    audit_reference = Column(String(64), ForeignKey("audit_logs.audit_id"), primary_key=True)
    owner_id = Column(String(64), nullable=False)
    owner_role = Column(String(64), nullable=False)
    claimed_at = Column(DateTime(timezone=True), nullable=False)
    acknowledged_at = Column(DateTime(timezone=True), nullable=True)


engine = create_async_engine(settings.database_url, echo=False, future=True)
AsyncSessionLocal = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)


async def init_db() -> None:
    """Create database tables if they do not exist."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        yield session
