"""M10 — the compiled artifact the online phase runs on.

`bundle` (load, save, the `Artifact` value) needs only Z3 and `core`. `build` compiles a
policy into one and imports the whole compiler; it is deliberately not imported here, so
`import src.artifact` stays safe in a process without Spot.
"""

from .bundle import FORMAT, Artifact, Explanations, TableStore, from_document, load, save

__all__ = ["FORMAT", "Artifact", "Explanations", "TableStore", "from_document", "load",
           "save"]
