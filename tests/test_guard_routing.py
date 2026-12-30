"""`PolicyGuard.observe`: the sequence a call named is used for that call only.

A call that names its sequence (`sequence_id`) is routed by `check`. A refused call is never
observed, so its routing stays behind; Python may later give a different call the same id. That
routing must not be applied to the later call: looking the later tool up among
`sequence_tools` raised KeyError and ended an episode (operations case_014).
"""

from src.guard import Event, PolicyGuard, ToolCall


class _Mapper:
    result_of = {"distance_checked": "check_distance"}
    sequence_tools = {"flag_policy_violation": "travel"}

    def request(self, text):
        return []

    def call(self, name, args):
        return None

    def results(self, name, args, output):
        return [Event("travel", "trip:a->b", "distance_checked", {"route": "a->b"}, {})]


class _Accepted:
    accepted = True


def _guard():
    guard = PolicyGuard({}, _Mapper())
    guard._check = lambda event: _Accepted()       # no monitors: only the routing is tested
    return guard


def test_a_stale_routing_is_not_applied_to_a_later_call_with_the_same_id():
    guard = _guard()
    refused = ToolCall("flag_policy_violation", {"sequence_id": "trip:c->d"})
    later = ToolCall("check_distance", {"origin": "a", "destination": "b"})
    guard._routed[id(later)] = (refused, "trip:c->d")     # as if `later` reused the id
    guard.observe(later, "{}", False)                      # raised KeyError before
    assert [e["slice"] for e in guard.log] == ["trip:a->b"]


def test_a_routed_call_still_gets_its_own_sequence():
    guard = _guard()
    guard.mapper.results = lambda name, args, output: [
        Event("travel", "trip:a->b", "violation_downgraded", {"booking": "B"}, {})]
    flag = ToolCall("flag_policy_violation", {"booking_id": "B", "sequence_id": "trip:x->y"})
    guard._routed[id(flag)] = (flag, "trip:x->y")
    guard.observe(flag, "{}", False)
    assert [e["slice"] for e in guard.log] == ["trip:x->y"]


def test_how_to_name_a_sequence_is_told_without_explain_too():
    """The routing instruction is the interface, not the monitor's feedback: the no-feedback
    arm gets it too (operations case_014 could not be passed without it), but not which
    sequence still owes an action."""
    class _Owes:
        accepted = False

    for explain in (True, False):
        guard = PolicyGuard({}, _Mapper(), explain=explain)
        guard.open = {("trip:a->b", "travel"), ("trip:c->d", "travel")}
        guard._ends = lambda: [("trip:c->d", "travel", _Owes())]
        event = Event("travel", "trip:a->b", "flag_policy_violation", {}, {})
        verdict = guard._sequence(ToolCall("flag_policy_violation", {}), event)
        assert not verdict.allowed
        assert "sequence_id" in verdict.feedback and "- trip:a->b" in verdict.feedback
        assert ("- trip:c->d (still owes an action" in verdict.feedback) is explain


def test_a_call_that_names_no_sequence_goes_to_the_only_open_one():
    """With one sequence of its part open, the guard routes the call there itself (and its
    result after it), whatever sequence the mapper put the event in: the mapper does not
    guess from what was worked on last."""
    guard = _guard()
    guard.open = {("trip:a->b", "travel")}
    flag = ToolCall("flag_policy_violation", {"booking_id": "unknown"})
    event = Event("travel", "booking:unknown", "flag_policy_violation", {}, {})
    routed = guard._sequence(flag, event)
    assert routed.slice_id == "trip:a->b"
    guard.mapper.results = lambda name, args, output: [
        Event("travel", "booking:unknown", "violation_downgraded", {"booking": "unknown"}, {})]
    guard.observe(flag, "{}", False)
    assert [e["slice"] for e in guard.log] == ["trip:a->b"]


def test_a_call_that_names_no_sequence_with_none_open_keeps_the_mappers():
    guard = _guard()
    event = Event("travel", "booking:unknown", "flag_policy_violation", {}, {})
    assert guard._sequence(ToolCall("flag_policy_violation", {}), event) is event
