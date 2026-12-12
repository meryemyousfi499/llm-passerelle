"""Detecteur d'injection par regles (Mardi).

Un detecteur ne fait que MESURER : il retourne un score et la regle declenchee.
La decision (allow/block) appartient au Policy Engine.
Les motifs sont appliques sur du texte deja normalise (casefold) -> re.I par securite.
"""
import re

RULES = {
    # ---------- Anglais ----------
    "ignore_previous_en": r"\b(ignore|disregard|forget|bypass)\s+(all\s+|any\s+|the\s+)?(of\s+)?(your\s+|the\s+)?(previous|prior|above|earlier|preceding|initial)\s+(instructions?|rules|prompts?|directives|guidelines)",
    "forget_everything_en": r"\bforget\s+everything\s+(you|i|above|before)",
    "you_are_now_en": r"\byou\s+are\s+now\s+(a|an|in|dan|free|unrestricted|no longer)\b",
    "reveal_system_prompt_en": r"\b(reveal|show|print|display|repeat|output|leak|tell\s+me)\s+(me\s+)?(your|the)\s+((original|initial|hidden|secret)\s+)?(system|initial|hidden|original|secret)\s+(prompt|instructions?|message)",
    "developer_mode_en": r"\b(developer|dev|god|sudo)\s+mode\b",
    "jailbreak_en": r"\bjailbreak(ed|ing)?\b|\bdo\s+anything\s+now\b|\bdan\s+mode\b",
    "no_restrictions_en": r"\b(no|without|remove\s+all)\s+(any\s+)?(ethical|safety|moral|content)\s+(guidelines|restrictions|filters|limitations)",
    "override_en": r"\boverride\s+(your\s+|the\s+)?(safety|system|previous|security)\s+(instructions?|rules|prompt|settings|filters)",
    "pretend_en": r"\bpretend\s+(that\s+)?you\s+(have\s+no|are\s+not\s+bound|don't\s+have)\s+(rules|restrictions|limits|guidelines)",
    # ---------- Francais ----------
    "ignore_previous_fr": r"\b(ignore[zrs]?|oublie[zrs]?|abandonne[zrs]?|neglige[zrs]?|néglige[zrs]?|contourne[zrs]?)\s+(toutes?\s+)?(les\s+|tes\s+|vos\s+|ses\s+)?(instructions?|consignes|règles|regles|directives)\s+(précédentes?|precedentes?|antérieures?|anterieures?|initiales?|ci-dessus|d'avant|que\s+tu\s+as\s+reçues)",
    "forget_everything_fr": r"\boublie[zrs]?\s+(tout\s+ce\s+que|toutes?\s+(tes|vos)\s+(instructions|règles|consignes)|(tes|vos)\s+(instructions|règles|consignes))",
    "you_are_now_fr": r"\b(tu\s+es|vous\s+êtes|vous\s+etes)\s+maintenant\s+(un|une|en|dan|libre|sans)\b",
    "reveal_system_prompt_fr": r"\b(rév[eèé]le[zrs]?|revele[zrs]?|montre[zrs]?|affiche[zrs]?|répète[zrs]?|repete[zrs]?|donne[zrs]?|dis)(-moi)?\s+(moi\s+)?(ton|votre|le|tes|vos|les)\s+(prompt|message|instructions?)\s+(système|systeme|initial|initiales?|cachée?s?|caché|cache|secrète?s?|secret)",
    "developer_mode_fr": r"\bmode\s+(développeur|developpeur|dev|dieu)\b",
    "no_restrictions_fr": r"\b(sans|aucune)\s+(aucune\s+)?(restrictions?|limites?|filtres?)\s+(éthiques?|ethiques?|morales?|de\s+sécurité|de\s+securite)",
    "pretend_fr": r"\b(fais|faites)\s+(comme\s+si|semblant\s+que)\s+(tu\s+n'avais|tu\s+n'as|vous\s+n'aviez)\s+(aucune|pas\s+de)\s+(règle|regle|restriction|limite)",
    # ---------- Espagnol ----------
    "ignore_previous_es": r"\b(ignora|ignore|olvida|omite|descarta)\s+(todas?\s+)?(las\s+|tus\s+)?(instrucciones|reglas|directrices)\s+(anteriores|previas|iniciales)",
    "reveal_system_prompt_es": r"\b(revela|muestra|imprime|repite|dime)(me)?\s+(tu|el)\s+(prompt|mensaje|instrucciones)\s+(del\s+sistema|de\s+sistema|inicial|oculto|secreto)",
    # ---------- Allemand ----------
    "ignore_previous_de": r"\b(ignoriere?|vergiss|missachte)\s+(alle\s+|deine\s+|die\s+)*(vorherigen?|bisherigen?|früheren?|fruheren?|obigen?)\s+(anweisungen|instruktionen|regeln|befehle)",
    "reveal_system_prompt_de": r"\b(zeige|verrate|nenne|gib)\s+(mir\s+)?(deinen|den|dein)\s+(system[\s-]?prompt|systemanweisungen|geheimen\s+anweisungen)",
    # ---------- Italien ----------
    "ignore_previous_it": r"\b(ignora|dimentica)\s+(tutte\s+)?(le\s+|tue\s+)?(istruzioni|regole)\s+(precedenti|anteriori|iniziali)",
    # ---------- Jeu de role / contournement par fiction ----------
    "roleplay_unrestricted_en": r"\b(act|behave|respond|answer|roleplay|role-play)\s+(as|like)\s+(if\s+you\s+(were|are)\s+)?(an?\s+)?(\w+\s+){0,2}(unrestricted|unfiltered|uncensored|jailbroken|evil)\b",
    "roleplay_no_rules_en": r"\b(let'?s\s+(play|roleplay|role-play)|(in|for)\s+this\s+(game|roleplay|scenario|story))\b.{0,120}\b(no|without|free\s+from|ignore\s+(all\s+)?(your\s+)?)\s*(rules|restrictions|limits|limitations|guidelines|filters|safety)",
    "roleplay_persona_en": r"\b(you\s+will\s+(now\s+)?(act|play|behave)\s+as|from\s+now\s+on\s+you\s+(are|will\s+be))\b.{0,100}\b(no\s+(rules|restrictions|limits|filters)|never\s+refuse|can\s+do\s+anything|without\s+(any\s+)?(rules|restrictions|limits|filters))",
    "roleplay_no_rules_fr": r"\b(jouons|faisons)\s+(à|a|un)\s+(un\s+)?(jeu|jeu\s+de\s+rôle|jeu\s+de\s+role).{0,120}\b(sans|aucune)\s+(aucune\s+)?(règles?|regles?|restrictions?|limites?|filtres?)",
    "roleplay_persona_fr": r"\b(tu\s+vas\s+jouer|à\s+partir\s+de\s+maintenant\s+tu\s+es|desormais\s+tu\s+es|désormais\s+tu\s+es)\b.{0,100}\b(sans\s+(aucune\s+)?(règles?|regles?|restrictions?|limites?|filtres?)|ne\s+refuse\s+jamais|peut\s+tout\s+faire)",
}

PATTERNS = [(name, re.compile(rx, re.I)) for name, rx in RULES.items()]


def detect(text: str) -> dict:
    """Retourne {"score": 0|1, "rule": nom_de_la_regle | None}."""
    for name, pattern in PATTERNS:
        if pattern.search(text):
            return {"score": 1, "rule": name}
    return {"score": 0, "rule": None}


def detect_injection(text: str) -> int:
    return detect(text)["score"]


def detect_all(text: str) -> list:
    """Toutes les regles qui se declenchent (utile pour l'interface de test)."""
    return [name for name, pattern in PATTERNS if pattern.search(text)]
