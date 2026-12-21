"""M9c — what a temporal rejection tells the generator (plan §8.1, M9c.0–M9c.7)."""

from .cascade import Outcome
from .feedback import Explainer, Feedback, Guidance, MissingTableError
from .render_llm import guidance_to_dict, outlook_to_dict, to_dict, to_json, to_prose

__all__ = ["Explainer", "Feedback", "Guidance", "MissingTableError", "Outcome",
           "guidance_to_dict", "outlook_to_dict", "to_dict", "to_json", "to_prose"]
