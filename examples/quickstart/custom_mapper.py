"""When your tools are not named like the policy's events: a mapper.

    PYTHONPATH=. python examples/quickstart/custom_mapper.py

The agent's tools here are `buy`, `protect`, `search` and `checkout`. The mapper says which
policy event each one is, which argument names the sequence (the customer), and where each
event field comes from. `checkout` is not checked before it runs: its *result* is the
policy's `finalize` event, read off the tool's output.
"""

from src import Map, Refused, Steer

steer = Steer(
    "examples/quickstart/shop.policy",
    mapper={
        "buy": Map("order", slice="customer", fields={"price": "amount"}),
        "protect": Map("warranty", slice="customer",
                       fields={"cost": lambda a: 10 if a["plan"] == "Basic" else 30}),
        "search": None,                      # not constrained by the policy
    },
    results={"checkout": Map("finalize", slice="customer")},
    k_max=3,
)
print(steer.report(), "\n")


# Tools as plain Python functions, guarded: checked before they run, observed after.
@steer.tool
def buy(customer: str, amount: float) -> dict:
    return {"ok": True}


@steer.tool
def protect(customer: str, plan: str) -> dict:
    return {"ok": True, "plan": plan}


@steer.tool
def checkout(customer: str) -> dict:
    return {"price": 70, "total": 70}     # what the shop's backend reports


buy(customer="c1", amount=70)
try:
    buy(customer="c1", amount=80)         # price is write-once: already 70
except Refused as refused:
    problem = next(line for line in refused.feedback.splitlines() if line.startswith("E_"))
    print("refused:", problem, "\n")

end = steer.done()                        # warranty and checkout are still owed
print("done allowed?", end.allowed)
print(end.feedback.split("## How to fix")[1].strip().splitlines()[0], "\n")
# (the full feedback, `end.feedback`, is what you would show the agent)

protect(customer="c1", plan="Gold")
checkout(customer="c1")
print("done allowed?", steer.done().allowed)
print("\n" + steer.report().splitlines()[-1])
