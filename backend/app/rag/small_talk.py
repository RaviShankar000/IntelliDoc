"""Canned replies for pure greetings / thanks / goodbyes.

Without this, "hi" goes through retrieval, finds nothing relevant and comes back as
"I could not find this information in the provided dataset."
"""
import re
from typing import Optional


_SMALL_TALK = {
    "greeting": (
        {"hi", "hii", "hello", "hey", "hey there", "hello there", "good morning",
         "good afternoon", "good evening", "namaste"},
        "Hello! I answer questions using only the documents and datasets you've loaded. "
        "Try asking something like \"What are the library hours?\"",
    ),
    "thanks": (
        {"thanks", "thank you", "thank you so much", "thanks a lot", "thx", "ty"},
        "You're welcome! Ask me anything else about your documents.",
    ),
    "bye": (
        {"bye", "goodbye", "see you", "see ya"},
        "Goodbye! Your uploaded documents stay available for this session.",
    ),
}


def small_talk_reply(query: str) -> Optional[str]:
    """Canned replies for pure greetings/thanks, so they don't hit retrieval and
    come back as "I could not find this information"."""
    normalized = re.sub(r"[^a-z ]", "", query.lower()).strip()
    normalized = re.sub(r"\s+", " ", normalized)
    for phrases, reply in _SMALL_TALK.values():
        if normalized in phrases:
            return reply
    return None
