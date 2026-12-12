"""Affiche le contenu de la table decisions (equivalent de SELECT * FROM decisions)."""
import sqlite3
import sys
from pathlib import Path

db = Path(__file__).resolve().parent.parent / "firewall.db"
if not db.exists():
    sys.exit("firewall.db introuvable : lance d'abord le serveur et envoie une requete.")
conn = sqlite3.connect(db)
for row in conn.execute("SELECT id, timestamp, direction, score, rule, decision, details_json FROM decisions ORDER BY id"):
    print(row)
