"""steergen in a dozen lines: the paper's equipment-booking policy, its tools as events.

    PYTHONPATH=. python examples/quickstart/quickstart.py

The first run compiles the policy (about 40 s with 6 workers) and caches the artifact in
out/steer/; later runs load it in under a second. Edit the policy and it recompiles.
"""

from src import Steer

steer = Steer("policies/paper/equipment_booking.policy", k_max=3, workers=6)
print(steer.report(), "\n")

# A tool call is checked before it runs. With no mapper, the tool *is* the policy event:
# its arguments are the event's fields, and `id` names the sequence (here, the user).
calls = [
    ("userDetails", {"id": "u1", "role": "Student", "balance": 0}),
    ("placeOrder", {"id": "u1", "device": "X1", "price": 980,
                    "kind": "Laptop", "kbd": 0, "mouse": 0}),     # over a student's budget
    ("placeOrder", {"id": "u1", "device": "X2", "price": 850,
                    "kind": "Laptop", "kbd": 0, "mouse": 0}),
]
for tool, args in calls:
    verdict = steer.check(tool, args)
    print("ALLOW" if verdict.allowed else "REFUSE", tool, args)
    if not verdict.allowed:
        print("  " + verdict.feedback.replace("\n", "\n  "))

end = steer.done()             # may the sequence end? not before warranty + finalize
print("\nDONE", "ALLOW" if end.allowed else "REFUSE\n  " + end.feedback.replace("\n", "\n  "))
print("\n" + steer.report())
