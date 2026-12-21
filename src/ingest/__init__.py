"""Untrusted model output -> typed `RawEvent`.

`ingest` is the boundary between a language model's string and the monitor's semantics.
It is deliberately its own package: the online processor must be able to import it without
importing the policy compiler (§6.4), and it is the one place that touches text the system
did not produce itself.
"""

from .decode import Decoded, decode_event, decode_events
from .json_parse import (
    JArray,
    JBool,
    JNull,
    JNumber,
    JObject,
    JString,
    JValue,
    parse,
    repair,
)
from .schema import EventContract, contracts, json_schema, sort_schema, task_block

__all__ = [
    "Decoded", "decode_event", "decode_events",
    "json_schema", "task_block", "contracts", "sort_schema", "EventContract",
    "parse", "repair",
    "JValue", "JString", "JNumber", "JBool", "JNull", "JArray", "JObject",
]
