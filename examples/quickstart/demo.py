"""The README's demo: an agent's tool calls on the paper's equipment-booking policy.

    PYTHONPATH=. python examples/quickstart/demo.py

Prints each call, the verdict, and the heart of the feedback the agent would get.
"""

import textwrap

from src import Steer


def section(feedback: str, heading: str) -> list[str]:
    """The lines of one `## heading` section of the feedback."""
    lines, inside = [], False
    for line in feedback.splitlines():
        if line.startswith("## "):
            inside = line[3:].startswith(heading)
        elif inside and line.strip():
            lines.append(line.strip())
    return lines


def show(call: str, verdict, *headings: str) -> None:
    print(f"agent  > {call}")
    if verdict.allowed:
        print("steer  ✓ ALLOW")
        return
    print("steer  ✗ REFUSE")
    for heading in headings:
        lines = section(verdict.feedback, heading)
        if heading == "Still owed":
            lines = ["still owed: " + ", ".join(dict.fromkeys(x.lstrip("- ") for x in lines))]
        for line in lines[:1]:
            line = line.replace(" (this set may not be minimal)", "")
            print(textwrap.fill(line, 80, initial_indent="         ",
                                subsequent_indent="           "))


steer = Steer("policies/paper/equipment_booking.policy", k_max=3, workers=6, verbose=False)
info = steer.compiled["equipment_booking"]
print(f"offline: compiled the policy in {info.compile_seconds:.1f} s "
      f"({'loaded from cache' if info.cached else 'now cached'})")
print("policy : students spend ≤ $1000, faculty ≤ $2000, incl. warranty; every order")
print("         needs a warranty and a finalize; X1 laptops need the Gold warranty")
print()

user = {"id": "u1"}
show("userDetails(role=Student, balance=0)",
     steer.check("userDetails", {**user, "role": "Student", "balance": 0}))
show("placeOrder(device=X1, price=980)",
     steer.check("placeOrder", {**user, "device": "X1", "price": 980, "kind": "Laptop",
                                "kbd": 0, "mouse": 0}), "Why", "How to fix")
show("placeOrder(device=X2, price=850)",
     steer.check("placeOrder", {**user, "device": "X2", "price": 850, "kind": "Laptop",
                                "kbd": 0, "mouse": 0}))
show("done()", steer.done(), "Still owed")
show("buyWarranty(device=X2, tier=Silver, wprice=150)",
     steer.check("buyWarranty", {**user, "device": "X2", "wprice": 150, "tier": "Silver"}))
show("finalize(cost=850, wcost=150)",
     steer.check("finalize", {**user, "role": "Student", "balance": 0, "price": 850,
                              "wprice": 150, "cost": 850, "wcost": 150, "bal": 0}))
show("done()", steer.done())
print()
print(steer.report().splitlines()[-1].replace("online:", "online:"))
