"""M9c.7 — `Feedback` for the generator, as JSON (a tool result) and as prose.

Both renderings carry the same facts. Every event is shown with its action *and* the labels
it carries: the action is what the model can emit, the labels are the policy's vocabulary,
and naming both is what lets the model connect a path to the obligation it discharges.
Hidden `@` labels are an implementation device and never shown.

Neither rendering names automaton states or edges. They are the monitor's implementation,
not the policy, and mean nothing to the generator; a path of events says the same thing in
terms it can act on. The `Feedback` value itself keeps them, for tests and inspection.

Prose is sectioned under `## ` headings — why, what is owed, what can be done instead — so
a model can find the part it needs rather than parse one paragraph.
"""

from __future__ import annotations

import json
from typing import Any

from ..core.events import RawEvent, plain_value, show_value
from .cascade import IMPOSSIBLE, LATER_THAN, NOW, WITHIN, Outcome
from .core_extract import CORE, NO_VALUES
from .counterfactual import Alternative
from .feedback import Feedback, Guidance, StrategyFeedback
from .obligations import Obligations
from .paths import Path, visible

# --- JSON ---------------------------------------------------------------------------------


def _event(event: RawEvent | None) -> dict[str, Any] | None:
    if event is None:
        return None
    return {"id": event.slice_id, "action": event.action,
            "payload": {k: _plain(v) for k, v in event.payload.items()},
            "locals": {k: _plain(v) for k, v in event.locals.items()}}


_plain = plain_value
_fmt = show_value


def _alternative(a: Alternative) -> dict[str, Any]:
    return {"rank": a.rank, "action": a.action, "event": _event(a.event),
            "labels": sorted(visible(a.labels))}


def _path(path: Path) -> list[dict[str, Any]]:
    return [{"event": _event(s.event), "labels": sorted(s.labels)} for s in path.steps]


def _owed(o: Obligations | None) -> dict[str, Any] | None:
    if o is None:
        return None
    return {"can_end": o.can_end, "min_events_to_end": o.min_dist,
            "must_still_happen": {"actions": list(o.required_actions),
                                  "labels": list(o.required_labels)},
            "can_no_longer_happen": list(o.forbidden_actions),
            "structural": True}


def to_dict(fb: Feedback) -> dict[str, Any]:
    out: dict[str, Any] = {
        "decision": fb.decision, "stage": fb.stage,
        "rejected": {"event": _event(fb.event), "labels": sorted(fb.labels)},
    }
    if fb.blocking is not None:
        out["blocking_values"] = {
            "status": fb.blocking.status, "minimal": fb.blocking.minimal,
            "values": [{"register": b.register, "value": _plain(b.value), "origin": b.origin}
                       for b in fb.blocking.values]}
    out["owed_after_this_event"] = _owed(fb.owed_after)
    out["owed_now"] = _owed(fb.owed_now)
    if fb.outcome is not None:
        out["action_outlook"] = outlook_to_dict(fb.outcome)
    out["alternatives"] = [_alternative(a) for a in fb.alternatives]
    if fb.strategy is not None:
        out["game"] = _strategy_dict(fb.strategy)
    out["omitted"] = list(fb.omitted)
    return out


def _strategy_dict(st: StrategyFeedback) -> dict[str, Any]:
    from .strategy import to_data
    return {"spoiling_answer": None if st.spoiler is None else
            {"event": _event(st.spoiler), "labels": sorted(st.spoiler_labels)},
            "guaranteed_within_calls": st.k, "k_max": st.k_max,
            "strategy": None if st.plan is None else to_data(st.plan, _event, bindings=st.bindings)}


def outlook_to_dict(o: Outcome) -> dict[str, Any]:
    return {"action": o.action, "kind": o.kind,
            "now": _alternative(o.now) if o.now else None,
            "deadline": o.deadline, "k_max": o.k_max,
            "paths": [_path(p) for p in o.paths],
            "first_steps": [_alternative(a) for a in o.first_steps]}


def guidance_to_dict(g: Guidance) -> dict[str, Any]:
    return {"owed_now": _owed(g.owed),
            "valid_next_actions": [_alternative(a) for a in g.alternatives],
            "omitted": list(g.omitted)}


def to_json(fb: Feedback | Guidance | Outcome) -> str:
    """Any of the three explanation values, as a JSON document."""
    if isinstance(fb, Guidance):
        return json.dumps(guidance_to_dict(fb), indent=1)
    if isinstance(fb, Outcome):
        return json.dumps(outlook_to_dict(fb), indent=1)
    return json.dumps(to_dict(fb), indent=1, sort_keys=False)


# --- prose --------------------------------------------------------------------------------


def show(event: RawEvent | None) -> str:
    if event is None:
        return "End"
    fields = [f"{k}={_fmt(v)}" for k, v in sorted(event.payload.items())]
    fields += [f"{k}={_fmt(v)}" for k, v in sorted(event.locals.items())]
    return f"{event.action}({', '.join(fields)})"


def _labelled(event: RawEvent | None, labels) -> str:
    if event is None:
        return "End"
    shown = sorted(visible(labels))
    return f"{show(event)} [labels: {', '.join(shown) or 'none'}]"


def _section(title: str, body: list[str]) -> list[str]:
    return [f"## {title}", *body, ""] if body else []


def _bullets(items) -> list[str]:
    return [f"- {item}" for item in items]


def outlook_lines(o: Outcome) -> list[str]:
    lines = []
    if o.kind == NOW and o.now is not None:
        lines.append(f"{o.action} is still possible now, e.g. "
                     f"{_labelled(o.now.event, o.now.labels)}.")
    elif o.kind == IMPOSSIBLE:
        lines.append(f"{o.action} can no longer happen in this sequence.")
    elif o.kind == WITHIN:
        lines.append(f"{o.action} becomes possible after {o.deadline - 1} other "
                     f"event(s) at the earliest ({o.deadline} including it). For example:")
        for i, path in enumerate(o.paths, 1):
            steps = " -> ".join(_labelled(s.event, s.labels) for s in path.steps)
            lines.append(f"{i}. {steps}")
    elif o.kind == LATER_THAN:
        starts = ", ".join(_labelled(a.event, a.labels) for a in o.first_steps)
        lines.append(f"{o.action} is possible, but needs more than {o.k_max} events. "
                     + (f"Ways to start: {starts}." if starts else ""))
    return lines


def _owed_sections(o: Obligations) -> list[str]:
    lines = []
    if o.can_end and o.required_actions:
        lines += _section("Still owed before this sequence may end",
                          _bullets(o.required_actions))
    if o.forbidden_actions:
        lines += _section("Can no longer happen", _bullets(o.forbidden_actions))
    return lines


def _omitted(omitted) -> list[str]:
    return _section("Not determined", _bullets(omitted)) if omitted else []


def guidance_prose(g: Guidance) -> str:
    lines = []
    if g.alternatives:
        lines += _section("Valid next actions now",
                          _bullets(_labelled(a.event, a.labels) for a in g.alternatives))
    elif not g.omitted:
        lines += _section("Valid next actions now",
                          ["None: no action can be taken in this sequence now."])
    lines += _owed_sections(g.owed)
    lines += _omitted(g.omitted)
    return "\n".join(lines).rstrip()


def _same_call(fb: Feedback) -> Alternative | None:
    """The refused call with other values that is accepted now, when it still does what the
    refused call did in the policy's terms: a refused call that matches a label is offered
    only a version that matches one too. One that matches none (an empty medicine, a blank
    recipient) is accepted only by no longer being what was asked: a value the solver made
    up, not a way to do it."""
    o = fb.outcome
    if not fb.detail or o is None or o.kind != NOW:
        return None
    same = ([o.now] if o.now is not None else []) + [
        a for a in fb.alternatives if a.action == o.action and a.event != fb.event]
    wanted = bool(visible(fb.labels))
    return next((a for a in same
                 if a.event is not None and (visible(a.labels) or not wanted)), None)


def _why(fb: Feedback) -> list[str]:
    """What is wrong with this call here, in terms of what can still be done."""
    o = fb.outcome
    if o is not None and o.exact:            # replayed through the monitor: not a guess
        if _same_call(fb) is not None:       # told first, before the path (`fixes`)
            return [f"{o.action} is not allowed with these values here, but it is allowed "
                    "now with other values (below)."]
        n = o.exact_deadline - 1
        return [f"This call is not allowed yet: {n} other step{'s' if n != 1 else ''} must "
                "come first. The same call, with the same values, is accepted after the "
                "steps below."]
    if "blocking values" in fb.omitted:      # what rules it out was not determined
        return []
    if fb.blocking is not None and fb.blocking.status == CORE:
        values = ", ".join(f"{b.register} = {_fmt(b.value)} ({b.origin})"
                           for b in fb.blocking.values)
        return [f"With {values}, no compliant completion exists"
                + ("." if fb.blocking.minimal else " (this set may not be minimal).")]
    if o is not None and o.kind == IMPOSSIBLE:
        return [f"{o.action} can no longer happen in this sequence, with any values."]
    if o is not None and o.kind == NOW and (not fb.detail or _same_call(fb) is not None):
        return [f"{o.action} is not allowed with these values here, but it is allowed now "
                "with other values (below)."]
    if o is not None and o.kind in (WITHIN, LATER_THAN):
        return [f"This call is not allowed at this point; below are the shortest accepted "
                f"ways to make a {o.action} call."]
    if fb.stage == "S4":
        return ["After this event no sequence of actions can reach a legal ending, "
                "whatever the values."]
    if fb.blocking is not None and fb.blocking.status == NO_VALUES:
        return ["After this event no completion exists, whatever the values."]
    return []


def fixes(fb: Feedback) -> tuple[str, ...]:
    """The repair a refusal states, from its feedback: the first step of the shortest
    accepted sequence ending in the same call, or what to do instead. Empty when the
    feedback says nothing more definite than the monitor's generic repair."""
    from .feedback import BindingFeedback, EndFeedback
    if isinstance(fb, BindingFeedback):
        return _binding_fixes(fb)
    if isinstance(fb, EndFeedback):
        if not fb.paths:
            return ()
        if len(fb.paths) == 1:
            steps = ", then ".join(show(s.event) for s in fb.paths[0].steps)
            return (f"finish the sequence before ending it: {steps}, then End",)
        firsts = list(dict.fromkeys(show(p.steps[0].event) for p in fb.paths))
        return (f"finish the sequence before ending it: first {' or '.join(firsts)}; then "
                "follow one of the sequences above to the end, then End",)
    if fb.strategy is not None:
        return _game_fixes(fb)
    o = fb.outcome
    # The same call with other values, accepted now, comes first: the agent can make it.
    same = _same_call(fb)
    now = (f"call {o.action} with values that are allowed now, e.g. {show(same.event)}"
           if same is not None else None)
    if o is not None and o.exact:
        firsts = list(dict.fromkeys(show(p.steps[0].event) for p in o.exact))
        first = firsts[0] if len(firsts) == 1 else " or ".join(firsts)
        exact = (f"do this first: {first}; then make the same {fb.event.action} call again, "
                 "with the same values")
        return (now, "or " + exact) if now else (exact,)
    if now:
        return (now,)
    if not fb.detail and o is not None and o.kind == NOW and o.now is not None:
        return (f"call {o.action} with values that are allowed now, e.g. "
                f"{show(o.now.event)}",)
    if o is not None and o.kind == IMPOSSIBLE:
        return (f"do not call {o.action} again in this sequence: take one of the valid next "
                "actions instead",)
    return ()


def _game_why(fb: Feedback) -> list[str]:
    st = fb.strategy
    out = []
    if st.spoiler is not None:
        out.append(f"{fb.event.action} may be answered with "
                   f"{_labelled(st.spoiler, st.spoiler_labels)}, and after that answer no "
                   "compliant completion exists. You do not choose the answer, so this call "
                   "is not safe here.")
    elif fb.stage == "S4":
        out.append("After this call no sequence of actions can reach a legal ending, "
                   "whatever the values.")
    elif fb.blocking is not None and fb.blocking.status in (CORE, NO_VALUES):
        out += _why(fb)
    if st.plan is not None and st.k is not None:
        out.append(f"{st.action} is guaranteed to be accepted within {st.k} call"
                   f"{'s' if st.k != 1 else ''} (this one included) if you follow the plan "
                   "below, whatever the tools return.")
    elif "plan" not in " ".join(fb.omitted):
        out.append(f"No plan guarantees {st.action} within {st.k_max} calls whatever the "
                   "tools return.")
    return out


def _game_prose(fb: Feedback, lines: list[str]) -> str:
    """F6: the refusal as a game: the spoiling answer, the plan, the strict next calls."""
    from .strategy import render
    st = fb.strategy
    lines += _section("Why", _game_why(fb))
    if st.plan is not None:
        plan = render(st.plan, bindings=st.bindings).splitlines()[1:]          # the heading is told in "Why"
        lines += _section("Plan (branches on what each tool returns; example values below "
                          "the first call are illustrative)", [p.rstrip() for p in plan])
    others = [a for a in fb.alternatives if a.action != fb.event.action or a.event != fb.event]
    if others:
        lines += _section("Calls that are safe now (every answer keeps a completion)",
                          _bullets(_labelled(a.event, a.labels) for a in others))
    elif "alternatives" not in fb.omitted:
        lines += _section("Calls that are safe now", ["None."])
    lines += _omitted(fb.omitted)
    return "\n".join(lines).rstrip()


def _game_fixes(fb: Feedback) -> tuple[str, ...]:
    st = fb.strategy
    if st.plan is None or not st.plan.root.choices:
        return ()
    first = st.plan.root.choices
    if len(first) == 1 and first[0].target:
        return (f"call {st.action} with values that are allowed now, e.g. "
                f"{show(first[0].example)}",)
    calls = " or ".join(dict.fromkeys(show(c.example) for c in first))
    then = ("then continue by what the tool returns" if any(c.answers for c in first)
            else "then continue with the plan")
    return (f"follow the plan: first {calls}; {then}",)


def _numbered(paths) -> list[str]:
    return [f"{i}. " + " -> ".join(_labelled(s.event, s.labels) for s in path.steps)
            for i, path in enumerate(paths, 1)]


def _end_prose(fb) -> str:
    lines: list[str] = []
    if fb.paths:
        lines += _section(f"Shortest ways to end this sequence ({fb.depth} event(s), then "
                          "End)", [f"{i}. " + " -> ".join(_labelled(s.event, s.labels)
                                                         for s in p.steps) + " -> End"
                                   for i, p in enumerate(fb.paths, 1)])
    else:
        lines += _section("Ending", [f"No way to end this sequence within {fb.k_max} "
                                     "events was found."])
    if fb.owed is not None and fb.owed.required_actions:
        lines += _section("Still owed", _bullets(fb.owed.required_actions))
    return "\n".join(lines).rstrip()


def _binding_prose(fb) -> str:
    action = fb.event.action
    lines: list[str] = []
    if fb.exact:
        lines += _section(f"To make this {action} call acceptable, do first (each sequence "
                          "ends in your call)", _numbered(fb.exact))
    elif fb.outcome is not None:
        lines += _section(f"When {action} can happen", outlook_lines(fb.outcome))
    return "\n".join(lines).rstrip()


def _path_dict(path) -> list[dict[str, Any]]:
    return [{"event": _event(s.event), "labels": sorted(s.labels)} for s in path.steps]


def binding_to_dict(fb) -> dict[str, Any]:
    out: dict[str, Any] = {"action": fb.event.action, "unbound_register": fb.register,
                           "exact": [_path_dict(p) for p in fb.exact],
                           "exact_within_events": fb.exact_deadline,
                           "outlook": None, "omitted": list(fb.omitted)}
    if fb.outcome is not None:
        out["outlook"] = outlook_to_dict(fb.outcome)
    return out


def _binding_fixes(fb) -> tuple[str, ...]:
    action = fb.event.action
    if fb.exact:
        firsts = list(dict.fromkeys(show(p.steps[0].event) for p in fb.exact))
        return (f"do this first: {' or '.join(firsts)}; then make the same {action} call "
                "again, with the same values",)
    o = fb.outcome
    if o is None:
        return ()
    if o.kind == WITHIN and o.paths:
        path = o.paths[0]
        before = ", then ".join(show(s.event) for s in path.steps[:-1])
        return (f"do this first: {before}; then call {show(path.steps[-1].event)} "
                f"({fb.register} is then stored)",)
    if o.kind == IMPOSSIBLE:
        return (f"do not call {action} again in this sequence: nothing can store "
                f"{fb.register} any more",)
    return ()


def end_to_dict(fb) -> dict[str, Any]:
    return {"within_events": fb.depth, "k_max": fb.k_max,
            "paths": [[{"event": _event(s.event), "labels": sorted(s.labels)}
                       for s in p.steps] for p in fb.paths],
            "owed": _owed(fb.owed), "omitted": list(fb.omitted)}


def to_prose(fb: Feedback | Guidance | Outcome) -> str:
    """Any of the three explanation values, as prose for the generator."""
    from .feedback import BindingFeedback, EndFeedback
    if isinstance(fb, EndFeedback):
        return _end_prose(fb)
    if isinstance(fb, BindingFeedback):
        return _binding_prose(fb)
    if isinstance(fb, Guidance):
        return guidance_prose(fb)
    if isinstance(fb, Outcome):
        return "\n".join(outlook_lines(fb))
    lines = _section("Rejected event", [_labelled(fb.event, fb.labels)])
    if fb.strategy is not None:
        return _game_prose(fb, lines)
    lines += _section("Why", _why(fb))

    o = fb.outcome
    if o is not None and o.exact:
        # Every path was replayed through the monitor before it is shown, and ends in the
        # rejected call itself.
        lines += _section("To make this call acceptable, do first (each sequence ends in "
                          "your call)", _numbered(o.exact))

    if fb.owed_after is not None and fb.owed_after.can_end and fb.owed_after.required_actions:
        lines += _section("This event would oblige", _bullets(fb.owed_after.required_actions))

    # The same action with other values is a valid next action too (never the refused event),
    # when it does something the policy tells apart (`_same_call`).
    others = [a for a in fb.alternatives
              if a.action != fb.event.action
              or (fb.detail and a.event is not None and a.event != fb.event
                  and visible(a.labels))]
    if o is not None and o.exact:            # the first steps of a way to the call, first
        first = {(p.steps[0].event.action, p.steps[0].labels) for p in o.exact}
        others.sort(key=lambda a: (a.event is None,
                                   (a.action, frozenset(visible(a.labels))) not in first))
    if others:
        lines += _section("Valid next actions now",
                          _bullets(_labelled(a.event, a.labels) for a in others))
    elif not fb.alternatives and "alternatives" not in fb.omitted:
        lines += _section("Valid next actions now",
                          ["None: no action can be taken in this sequence now."])

    # A NOW outcome whose only example is a made-up value (`_same_call`) is not told.
    if o is not None and not o.exact and not (fb.detail and o.kind == NOW
                                              and _same_call(fb) is None):
        title = f"When {o.action} can still happen"
        if o.kind == WITHIN and o.paths:
            # Every path was replayed through the monitor before it is shown.
            title += " (example sequences that would be accepted)"
        lines += _section(title, outlook_lines(o))
    lines += _omitted(fb.omitted)
    return "\n".join(lines).rstrip()
