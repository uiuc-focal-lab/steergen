"""The README's demo: the paper's three traces on the equipment-booking policy.

    PYTHONPATH=. python examples/quickstart/demo.py

Each trace ends in a refused call. steergen's feedback answers one question about it, the
agent follows the feedback, and the task goes on. The feedback lines printed here are taken
from steergen's own output (`verdict.feedback`); only the layout is the demo's, and the
`note:` lines are the demo's narration.
"""

from __future__ import annotations

import re

from src import Steer

LAPTOP = {"kind": "Laptop", "kbd": 0, "mouse": 0}
WIDTH = 86


def section(feedback: str, heading: str) -> list[str]:
    """The non-empty lines of the `## heading...` section of the feedback."""
    lines, inside = [], False
    for line in feedback.splitlines():
        if line.startswith("## "):
            inside = line[3:].startswith(heading)
        elif inside and line.strip():
            lines.append(line.strip().removeprefix("- ").removeprefix("1. "))
    return lines


def short(text: str) -> str:
    """Drop the label annotations and the solver's caveat, to fit the screen."""
    for noise in (" [labels: OrderLaptop]", " [labels: BuyWarranty]",
                  " [labels: Faculty, Finalize]", " (this set may not be minimal)",
                  " (stored earlier)", " (set by this event)"):
        text = text.replace(noise, "")
    return text


def call(steer: Steer, user: str, tool: str, shown: str, **args) -> str:
    verdict = steer.check(tool, {"id": user, **args})
    mark = "✓ ALLOW" if verdict.allowed else "✗ REFUSE"
    print(f"agent ▸ {shown:<{WIDTH - 18}} {mark}")
    return verdict.feedback


def problem(feedback: str) -> str:
    """The `## Problem` line without its code and the stored values."""
    text = section(feedback, "Problem")[0].split(": ", 1)[1]
    return text.split(" (stored values")[0]


def wrong(*lines: str, note: str | None = None) -> None:
    """What steergen says is wrong, then the demo's note, then the question to the model."""
    print("  ! what's wrong?")
    for line in lines:
        print(f"    {line}")
    if note:
        print(f"    note: {note}")
    print("  ? what should the model do now?")


def answer(question: str, *lines: str) -> None:
    print(f"  {question}")
    for line in lines:
        print(f"    → {line}")


def header(text: str) -> None:
    steer.reset()                 # each trace is its own episode
    print()
    print(f"━━ {text} " + "━" * max(0, WIDTH - len(text) - 4))


steer = Steer("policies/paper/equipment_booking.policy", k_max=3, workers=6, verbose=False)
info = steer.compiled["equipment_booking"]
print(f"offline ▸ policy compiled once in {info.compile_seconds:.1f} s "
      f"({'loaded from cache' if info.cached else 'now cached'})")
print("online  ▸ every tool call is checked before it runs; a refusal comes with feedback")
print("policy  ▸ budget $1000 student / $2000 faculty, warranty included; each order needs a")
print("          warranty, then finalize; X1 needs Gold ($120); nothing after finalize")

# Trace 1: valid extensions.
header("Trace 1 · student u1 · looking ahead")
call(steer, "u1", "userDetails", "userDetails(role=Student, balance=0)",
     role="Student", balance=0)
fb = call(steer, "u1", "placeOrder", "placeOrder(device=X1, price=980)",
          device="X1", price=980, **LAPTOP)
why = short(section(fb, "Why")[0]).replace(", no compliant", ":\nno compliant")
wrong(*why.splitlines(),
      "the order obliges " + " and ".join(section(fb, "This event would oblige")),
      note="X1 needs the Gold warranty ($120): $980 + $120 > $1000")
answer("Q1 · can the call succeed with other arguments?",
       short(section(fb, "When placeOrder can still happen")[0])
       .removeprefix("placeOrder is ").rstrip(".").replace("e.g. ", "e.g.\n      "))
call(steer, "u1", "placeOrder", "placeOrder(device=X2, price=850)",
     device="X2", price=850, **LAPTOP)

# Trace 2: impossibility.
header("Trace 2 · student u3 · after finalize")
call(steer, "u3", "userDetails", "userDetails(role=Student, balance=0)",
     role="Student", balance=0)
call(steer, "u3", "placeOrder", "placeOrder(device=X2, price=850)",
     device="X2", price=850, **LAPTOP)
call(steer, "u3", "buyWarranty", "buyWarranty(device=X2, tier=Silver, wprice=150)",
     device="X2", tier="Silver", wprice=150)
call(steer, "u3", "finalize", "finalize(cost=850, wcost=150)", role="Student", balance=0,
     price=850, wprice=150, cost=850, wcost=150, bal=0)
fb = call(steer, "u3", "placeOrder", "placeOrder(device=X2, price=850)",
          device="X2", price=850, **LAPTOP)
wrong(problem(fb), note="the booking was already finalized")
valid = [a.split("(")[0].split(" [")[0] for a in section(fb, "Valid next actions now")]
answer("Q2 · can this call ever be accepted?",
       section(fb, "Why")[0],
       section(fb, "How to fix")[0].split(": take")[0] + ": take a valid next action,\n      ["
       + ", ".join(a if a == "End" else a + "(…)" for a in valid) + "]")

# Trace 3: fixed-depth occurrence.
header("Trace 3 · faculty u2 · a missing step")
call(steer, "u2", "userDetails", "userDetails(role=Faculty, balance=0)",
     role="Faculty", balance=0)
call(steer, "u2", "placeOrder", "placeOrder(device=X4, price=1800)",
     device="X4", price=1800, **LAPTOP)
fb = call(steer, "u2", "finalize", "finalize(cost=1800, wcost=150)", role="Faculty",
          balance=0, price=1800, wprice=150, cost=1800, wcost=150, bal=0)
register = re.search(r"reads (\w+),", problem(fb)).group(1)
binder = re.search(r"must come first: (\w+)\(", section(fb, "How to fix")[0]).group(1)
wrong(f"{register} is not bound: {binder} was not called")
path = short(section(fb, "To make this finalize call acceptable")[0]).split(" -> ")
answer("Q3 · what is the shortest way to make it succeed?  (within 2 calls)",
       path[0], path[1].split("(")[0] + "(...)  — the same call, now accepted")
call(steer, "u2", "buyWarranty", "buyWarranty(device=X4, tier=Silver, wprice=150)",
     device="X4", tier="Silver", wprice=150)
call(steer, "u2", "finalize", "finalize(cost=1800, wcost=150)", role="Faculty",
     balance=0, price=1800, wprice=150, cost=1800, wcost=150, bal=0)
end = steer.done()                # every obligation of the sequence met?
print(f"agent ▸ {'done()':<{WIDTH - 18}} {'✓ ALLOW' if end.allowed else '✗ REFUSE'}")
if end.allowed:
    print("✓ task completed: every step is provably policy compliant")

print()
print("online  ▸ " + steer.report().splitlines()[-1].removeprefix("online: "))
