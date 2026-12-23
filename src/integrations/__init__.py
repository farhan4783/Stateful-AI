"""Aura multi-platform messaging & workspace integrations (Discord, Slack, WhatsApp)."""

from src.integrations.discord_bot import DiscordAffectiveAdapter
from src.integrations.slack_whatsapp import SlackAffectiveAdapter, WhatsAppAffectiveAdapter

__all__ = [
    "DiscordAffectiveAdapter",
    "SlackAffectiveAdapter",
    "WhatsAppAffectiveAdapter",
]
