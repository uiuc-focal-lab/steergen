"""`src.steer.Steer`: policy files (and a mapper) in, a guard for tool calls out; compiled
once, cached, with the offline compilation time reported."""

from __future__ import annotations

import json

import pytest
from src import Map, Refused, Steer

SHOP = """policy Shop { id : String
  sort Plan = {Basic, Gold}
  register price  : Real
  register plan   : Plan
  event order[↓price]()                 well_formed price > 0
  event warranty[↓plan](local cost : Real)
    well_formed (plan == Basic and cost == 10) or (plan == Gold and cost == 30)
  event finalize[↑price](local total : Real)    well_formed total == price
  event browse[]()                      well_formed true
  eventLabel Order[↓price]       matches order when true
  eventLabel Warranty[↓plan]     matches warranty when true
  eventLabel Finalize[↑price]    matches finalize when true
  formula G(Order[↓price] implies F Warranty[↓plan])
      and G(Order[↓price] implies F Finalize[↑price])
}"""


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    root = tmp_path_factory.mktemp("steer")
    policy = root / "shop.policy"
    policy.write_text(SHOP)
    return policy, root / "cache"


@pytest.fixture(scope="module")
def steer(files):
    policy, cache = files
    return Steer(policy, k_max=3, cache_dir=cache, verbose=False)


def test_compiles_once_then_loads_from_the_cache(files, steer):
    info = steer.compiled["shop"]
    assert not info.cached and info.artifact.is_file()
    assert {"parse and typecheck", "automaton", "extendability table",
            "explanation tables"} <= set(info.stages)
    assert info.compile_seconds > 0
    again = Steer(files[0], k_max=3, cache_dir=files[1], verbose=False)
    cached = again.compiled["shop"]
    assert cached.cached and cached.stages == info.stages     # the original timings
    assert "loaded from cache" in again.report() and "compiled in" in steer.report()
    assert again.timings()["shop"]["cached"] is True
    # Another depth is another artifact.
    assert not Steer(files[0], k_max=2, cache_dir=files[1], verbose=False).compiled[
        "shop"].cached


def test_identity_mapper_checks_calls_and_ending(steer):
    steer.reset()
    assert steer.check("browse", {"id": "c1"}).allowed
    assert steer.check("order", {"id": "c1", "price": 50}).allowed
    end = steer.done()
    assert not end.allowed and "Shortest ways to end this sequence" in end.feedback
    assert steer.would_allow("warranty", {"id": "c1", "plan": "Gold", "cost": 30})
    assert not steer.would_allow("warranty", {"id": "c1", "plan": "Gold", "cost": 10})
    assert steer.check("warranty", {"id": "c1", "plan": "Basic", "cost": 10}).allowed
    assert steer.check("finalize", {"id": "c1", "price": 50, "total": 50}).allowed
    assert steer.done().allowed
    assert "online: " in steer.report()


def test_a_tool_no_policy_declares_is_not_constrained(steer):
    steer.reset()
    assert steer.check("send_email", {"to": "x"}).allowed


def test_bad_arguments_are_told_not_crashed(steer):
    steer.reset()
    missing = steer.check("order", {"price": 50})
    assert not missing.allowed and "'id'" in missing.feedback
    wrong = steer.check("warranty", {"id": "c1", "plan": "Platinum", "cost": 10})
    assert not wrong.allowed and "Platinum" in wrong.feedback


def test_a_table_mapper_renames_fields_and_reads_results(files):
    steer = Steer(files[0], k_max=3, cache_dir=files[1], verbose=False,
                  mapper={"buy": Map("order", slice="customer", fields={"price": "amount"}),
                          "protect": Map("warranty", slice="customer",
                                         fields={"cost": lambda a: 10 if a["plan"] == "Basic"
                                                 else 30}),
                          "search": None},
                  results={"checkout": Map("finalize", slice="customer")})
    assert steer.check("search", {"q": "x"}).allowed
    assert steer.check("buy", {"customer": "c9", "amount": 70}).allowed
    assert not steer.check("buy", {"customer": "c9", "amount": 80}).allowed   # price is set
    assert steer.check("protect", {"customer": "c9", "plan": "Gold"}).allowed
    # finalize is read off checkout's output, not proposed by the agent
    steer.observe("checkout", {"customer": "c9"}, {"price": 70, "total": 70})
    assert steer.done().allowed


def test_guarded_tool_decorator(files):
    steer = Steer(files[0], k_max=3, cache_dir=files[1], verbose=False)
    ran = []

    @steer.tool
    def order(id, price):
        ran.append(price)
        return {"ok": True}

    assert order(id="c2", price=5) == {"ok": True}
    with pytest.raises(Refused) as refused:
        order(id="c2", price=6)
    assert ran == [5] and refused.value.feedback


def test_tool_schemas_follow_the_policy(steer):
    schemas = {s["name"]: s["input_schema"] for s in steer.tool_schemas()}
    assert set(schemas) == {"order", "warranty", "finalize", "browse"}
    assert schemas["warranty"]["properties"]["plan"] == {"type": "string",
                                                         "enum": ["Basic", "Gold"]}
    assert schemas["order"]["properties"]["price"] == {"type": "number"}
    json.dumps(schemas)


def test_several_policies_by_part(files, tmp_path):
    other = tmp_path / "audit.policy"
    other.write_text("""policy Audit { id : String
  event order[](local note : String)  well_formed true
  eventLabel Order[] matches order when true
  formula true
}""")
    with pytest.raises(ValueError, match="two policies"):
        Steer([files[0], files[0]], cache_dir=files[1], verbose=False)
    both = Steer({"shop": files[0], "audit": other}, k_max=3, cache_dir=files[1],
                 verbose=False)
    # `order` is declared by both: one call, two events; the audit's needs `note`.
    assert not both.check("order", {"id": "c3", "price": 5}).allowed
    assert both.check("order", {"id": "c3", "price": 5, "note": "n"}).allowed
