"""UI strings in English and German (recognition labels live in core/labels.py)."""
from __future__ import annotations

STRINGS = {
    "system_online": ("SYSTEM ONLINE", "SYSTEM ONLINE"),
    "system_loading": ("SYSTEM BOOTING", "SYSTEM STARTET"),
    "camera_active": ("CAMERA ACTIVE", "KAMERA AKTIV"),
    "camera_lost": ("CAMERA OFFLINE", "KAMERA OFFLINE"),
    "tracked": ("TRACKED PERSONS", "PERSONEN"),
    "posture": ("POSTURE", "HALTUNG"),
    "movement": ("MOVEMENT", "BEWEGUNG"),
    "head": ("HEAD", "KOPF"),
    "gaze": ("GAZE", "BLICK"),
    "facing": ("BODY", "KÖRPER"),
    "left_hand": ("LEFT HAND", "LINKE HAND"),
    "right_hand": ("RIGHT HAND", "RECHTE HAND"),
    "actions": ("ACTIONS", "AKTIONEN"),
    "confidence": ("CONFIDENCE", "KONFIDENZ"),
    "uncertain": ("UNCERTAIN", "UNSICHER"),
    "not_visible": ("NOT VISIBLE", "NICHT SICHTBAR"),
    "unknown": ("UNKNOWN", "UNBEKANNT"),
    "fingers": ("FINGERS", "FINGER"),
    "paused": ("TRACKING PAUSED", "TRACKING PAUSIERT"),
    "no_signal": ("NO SIGNAL", "KEIN SIGNAL"),
    "events": ("EVENT TIMELINE", "EREIGNIS-TIMELINE"),
    "live_analysis": ("LIVE ANALYSIS", "LIVE-ANALYSE"),
    "ai_modules": ("AI MODULES", "KI-MODULE"),
    "settings": ("SETTINGS", "EINSTELLUNGEN"),
    "pause": ("PAUSE", "PAUSE"),
    "record": ("REC", "AUFNAHME"),
    "export": ("EXPORT", "EXPORT"),
    "logging": ("LOGGING", "PROTOKOLL"),
    "no_persons": ("NO PERSONS DETECTED", "KEINE PERSONEN ERKANNT"),
    "head_only": ("HEAD DIRECTION ONLY", "NUR KOPFRICHTUNG"),
    "exp_note": ("(EXP) = experimental detection", "(EXP) = experimentelle Erkennung"),
    "tracked_for": ("TRACKED", "VERFOLGT"),
    "gesture_ctrl": ("GESTURE CONTROL", "GESTENSTEUERUNG"),
    # privacy notice before the first start
    "privacy_title": ("Before you start: your privacy", "Bevor es losgeht: dein Datenschutz"),
    "privacy_local": (
        "<b>Your camera images stay on this computer.</b> The app does not upload images, recordings or "
        "detected movements.",
        "<b>Deine Kamerabilder bleiben auf diesem Computer.</b> Die App lädt keine Bilder, Aufnahmen oder "
        "erkannten Bewegungen hoch."),
    "privacy_mediapipe": (
        "<b>Hands and face:</b> this part uses MediaPipe by Google. According to Google, MediaPipe sends data about "
        "performance and usage to Google, but no images "
        "(<a style='color:#00f0ff' href='{policy}'>Google privacy policy</a>). "
        "If you choose <i>Body only</i>, MediaPipe is not loaded.",
        "<b>Hände und Gesicht:</b> Dieser Teil nutzt MediaPipe von Google. Laut Google sendet MediaPipe Daten zu "
        "Leistung und Nutzung an Google, aber keine Bilder "
        "(<a style='color:#00f0ff' href='{policy}'>Datenschutzerklärung von Google</a>). "
        "Wenn du <i>Nur Körper</i> wählst, wird MediaPipe nicht geladen."),
    "privacy_people": ("<b>Other people:</b> please only film people who know about it and agree.",
                       "<b>Andere Personen:</b> Bitte filme nur Menschen, die davon wissen und einverstanden sind."),
    "privacy_later": ("You can change your choice later in the settings.",
                      "Du kannst deine Wahl später in den Einstellungen ändern."),
    "privacy_quit": ("Quit", "Beenden"),
    "privacy_body": ("Body only", "Nur Körper"),
    "privacy_all": ("Body, hands and face", "Körper, Hände und Gesicht"),
}


def tr(key: str, lang: str = "en") -> str:
    v = STRINGS.get(key)
    if v is None:
        return key.upper()
    return v[1] if lang == "de" else v[0]
