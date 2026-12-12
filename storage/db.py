"""Journalisation SQLite : une ligne par requete.

Retrocompatibilite : la table `decisions` de la semaine 1 est conservee ; les nouvelles colonnes sont
ajoutees par migration (`ALTER TABLE ... ADD COLUMN`) a l'ouverture, sans perte de donnees. Les anciennes
lignes ont simplement NULL dans les nouvelles colonnes.

Jamais de texte brut en base : hash SHA-256 + extrait masque (les secrets/PII sont retires avant extraction).
"""
import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    direction TEXT NOT NULL,
    prompt_hash TEXT,
    score INTEGER,
    rule TEXT,
    decision TEXT,
    details_json TEXT
);
"""

# colonnes ajoutees apres la semaine 1 : (nom, type SQL)
NEW_COLUMNS = [
    ("app_id", "TEXT"),
    ("method_used", "TEXT"),
    ("aggregate_score", "REAL"),
    ("per_detector_scores", "TEXT"),      # JSON {detecteur: score}
    ("action", "TEXT"),                   # allow | flag | redact | block | error
    ("input_latency_ms", "REAL"),
    ("output_latency_ms", "REAL"),
    ("total_latency_ms", "REAL"),
    ("redacted_output", "TEXT"),
]
INDEXES = ["method_used", "action", "app_id"]


def db_path() -> str:
    return os.environ.get("FIREWALL_DB", "firewall.db")


def _conn():
    conn = sqlite3.connect(db_path())
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = _conn()
    try:
        conn.executescript(SCHEMA)
        existing = {row["name"] for row in conn.execute("PRAGMA table_info(decisions)")}
        for name, sql_type in NEW_COLUMNS:
            if name not in existing:
                conn.execute(f"ALTER TABLE decisions ADD COLUMN {name} {sql_type}")
        for col in INDEXES:
            conn.execute(f"CREATE INDEX IF NOT EXISTS idx_decisions_{col} ON decisions({col})")
        conn.commit()
    finally:
        conn.close()


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log_decision(direction, text, score, rule, decision, latency_ms=None, extra=None):
    """API historique (semaine 1), conservee. Remplit aussi `action` et `total_latency_ms`."""
    details = {"latency_ms": latency_ms, "excerpt": text[:80]}
    if extra:
        details.update(extra)
    conn = _conn()
    try:
        conn.execute(
            "INSERT INTO decisions (timestamp, direction, prompt_hash, score, rule, decision, details_json,"
            " action, total_latency_ms) VALUES (?,?,?,?,?,?,?,?,?)",
            (_now(), direction, _hash(text), score, rule, decision,
             json.dumps(details, ensure_ascii=False), decision, latency_ms),
        )
        conn.commit()
    finally:
        conn.close()


def log_request(*, text, direction, app_id, method_used, aggregate_score, rule, action,
                per_detector_scores=None, input_latency_ms=None, output_latency_ms=None,
                total_latency_ms=None, redacted_output=None, excerpt=None, extra=None):
    """Une ligne par requete (entree + eventuellement sortie). `excerpt` doit deja etre masque."""
    details = {"latency_ms": total_latency_ms, "excerpt": (excerpt if excerpt is not None else "")[:80]}
    if extra:
        details.update(extra)
    conn = _conn()
    try:
        conn.execute(
            "INSERT INTO decisions (timestamp, direction, prompt_hash, score, rule, decision, details_json,"
            " app_id, method_used, aggregate_score, per_detector_scores, action, input_latency_ms,"
            " output_latency_ms, total_latency_ms, redacted_output) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (_now(), direction, _hash(text), aggregate_score, rule, action,
             json.dumps(details, ensure_ascii=False), app_id, method_used, aggregate_score,
             json.dumps(per_detector_scores or {}), action, input_latency_ms, output_latency_ms,
             total_latency_ms, redacted_output),
        )
        conn.commit()
    finally:
        conn.close()


def last_decisions(limit=20, method=None, action=None, app_id=None, offset=0):
    """Dernieres lignes, filtrables. `method="policy"` inclut aussi les variantes `policy:<strategie>`."""
    limit = max(1, min(int(limit), 500))
    where, params = [], []
    if method:
        # les lignes de la semaine 1 (method_used NULL) etaient toutes produites par l'heuristique regex
        legacy = " OR method_used IS NULL" if method == "heuristic" else ""
        where.append(f"(method_used = ? OR method_used LIKE ?{legacy})")
        params += [method, method + ":%"]
    if action:
        where.append("COALESCE(action, decision) = ?")
        params.append(action)
    if app_id:
        where.append("app_id = ?")
        params.append(app_id)
    sql = "SELECT * FROM decisions"
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " ORDER BY id DESC LIMIT ? OFFSET ?"
    conn = _conn()
    try:
        rows = conn.execute(sql, params + [limit, max(0, int(offset))]).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()
