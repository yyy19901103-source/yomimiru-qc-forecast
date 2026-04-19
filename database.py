"""
YomiMiru QC Forecast - データベース層
SQLAlchemy + SQLite でセッション・詰まりデータを永続化する
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
from sqlalchemy import (
    Boolean, Column, DateTime, Float, ForeignKey,
    Integer, String, Text, create_engine, event,
)
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker

import config


# ── SQLAlchemy モデル ─────────────────────────────────────────────────────────

class Base(DeclarativeBase):
    pass


class SessionRecord(Base):
    """音読セッション 1 回分のサマリ"""
    __tablename__ = "sessions"

    id            = Column(Integer, primary_key=True, autoincrement=True)
    date          = Column(DateTime, nullable=False, index=True)
    child_name    = Column(String(64), nullable=False, index=True)
    text_name     = Column(String(128), nullable=False)
    audio_filename= Column(String(256), nullable=True)

    # 読解品質指標
    total_words   = Column(Integer, nullable=False, default=0)
    duration_s    = Column(Float, nullable=False, default=0.0)
    wpm           = Column(Float, nullable=False, default=0.0)   # words per minute
    pause_count   = Column(Integer, nullable=False, default=0)
    stumble_count = Column(Integer, nullable=False, default=0)   # Isolation Forest で検知
    anomaly_rate  = Column(Float, nullable=False, default=0.0)   # stumble / pause
    avg_gap_ms    = Column(Float, nullable=False, default=0.0)   # 平均ポーズ長 (ms)
    p95_gap_ms    = Column(Float, nullable=False, default=0.0)   # 95%ile ポーズ長 (ms)

    # メモ
    notes         = Column(Text, nullable=True)
    created_at    = Column(DateTime, default=datetime.utcnow)

    stumbles = relationship("StumbleRecord", back_populates="session",
                            cascade="all, delete-orphan")

    def to_dict(self) -> dict:
        return {c.name: getattr(self, c.name) for c in self.__table__.columns}


class StumbleRecord(Base):
    """セッション内の個々の「詰まり」"""
    __tablename__ = "stumbles"

    id              = Column(Integer, primary_key=True, autoincrement=True)
    session_id      = Column(Integer, ForeignKey("sessions.id"), nullable=False, index=True)

    # タイミング
    gap_start_s     = Column(Float, nullable=False)
    gap_end_s       = Column(Float, nullable=False)
    gap_duration_ms = Column(Float, nullable=False)

    # 前後の単語
    word_before     = Column(String(64), nullable=True)
    word_after      = Column(String(64), nullable=True)

    # 構文情報 (spaCy / Stanza)
    pos_tag         = Column(String(32), nullable=True)   # Universal POS
    dep_label       = Column(String(32), nullable=True)   # 依存関係ラベル
    syntax_category = Column(String(64), nullable=True)   # 日本語カテゴリ名
    kanji_run_len   = Column(Integer, nullable=True)      # word_after の漢字連続数

    # Isolation Forest
    is_anomaly      = Column(Boolean, nullable=False, default=False)
    anomaly_score   = Column(Float, nullable=True)        # 負値が大きいほど外れ値

    session = relationship("SessionRecord", back_populates="stumbles")

    def to_dict(self) -> dict:
        return {c.name: getattr(self, c.name) for c in self.__table__.columns}


# ── DB 初期化 ─────────────────────────────────────────────────────────────────

def get_engine():
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{config.DB_PATH}", echo=False)
    # WAL モードで読み書き競合を軽減
    @event.listens_for(engine, "connect")
    def set_wal(dbapi_conn, _):
        dbapi_conn.execute("PRAGMA journal_mode=WAL")
    return engine


def init_db(engine=None) -> None:
    if engine is None:
        engine = get_engine()
    Base.metadata.create_all(engine)


_engine = None
_SessionLocal = None


def get_session() -> Session:
    global _engine, _SessionLocal
    if _engine is None:
        _engine = get_engine()
        init_db(_engine)
        _SessionLocal = sessionmaker(bind=_engine)
    return _SessionLocal()


# ── CRUD ─────────────────────────────────────────────────────────────────────

def save_session(metrics: dict, stumbles: list[dict],
                 child_name: str, text_name: str,
                 audio_filename: Optional[str] = None,
                 date: Optional[datetime] = None,
                 notes: Optional[str] = None) -> int:
    """セッション + 詰まりデータを DB に保存し、session.id を返す"""
    with get_session() as db:
        rec = SessionRecord(
            date=date or datetime.now(),
            child_name=child_name,
            text_name=text_name,
            audio_filename=audio_filename,
            total_words=metrics.get("total_words", 0),
            duration_s=metrics.get("duration_s", 0.0),
            wpm=metrics.get("wpm", 0.0),
            pause_count=metrics.get("pause_count", 0),
            stumble_count=metrics.get("stumble_count", 0),
            anomaly_rate=metrics.get("anomaly_rate", 0.0),
            avg_gap_ms=metrics.get("avg_gap_ms", 0.0),
            p95_gap_ms=metrics.get("p95_gap_ms", 0.0),
            notes=notes,
        )
        db.add(rec)
        db.flush()  # id を確定

        for s in stumbles:
            db.add(StumbleRecord(
                session_id=rec.id,
                gap_start_s=s.get("gap_start_s", 0.0),
                gap_end_s=s.get("gap_end_s", 0.0),
                gap_duration_ms=s.get("gap_duration_ms", 0.0),
                word_before=s.get("word_before"),
                word_after=s.get("word_after"),
                pos_tag=s.get("pos_tag"),
                dep_label=s.get("dep_label"),
                syntax_category=s.get("syntax_category"),
                kanji_run_len=s.get("kanji_run_len"),
                is_anomaly=s.get("is_anomaly", False),
                anomaly_score=s.get("anomaly_score"),
            ))

        db.commit()
        return rec.id


def load_sessions(child_name: Optional[str] = None) -> pd.DataFrame:
    """全セッション (または特定の子) を DataFrame で返す"""
    with get_session() as db:
        q = db.query(SessionRecord)
        if child_name:
            q = q.filter(SessionRecord.child_name == child_name)
        rows = [r.to_dict() for r in q.order_by(SessionRecord.date).all()]
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def load_stumbles(session_id: Optional[int] = None,
                  child_name: Optional[str] = None) -> pd.DataFrame:
    """詰まりデータを DataFrame で返す"""
    with get_session() as db:
        q = (db.query(StumbleRecord, SessionRecord.child_name, SessionRecord.date)
               .join(SessionRecord))
        if session_id is not None:
            q = q.filter(StumbleRecord.session_id == session_id)
        if child_name:
            q = q.filter(SessionRecord.child_name == child_name)
        rows = []
        for stumble, cname, date in q.all():
            d = stumble.to_dict()
            d["child_name"] = cname
            d["date"] = date
            rows.append(d)
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def list_children() -> list[str]:
    with get_session() as db:
        return [r[0] for r in db.query(SessionRecord.child_name).distinct().all()]


def delete_session(session_id: int) -> None:
    with get_session() as db:
        rec = db.query(SessionRecord).get(session_id)
        if rec:
            db.delete(rec)
            db.commit()
