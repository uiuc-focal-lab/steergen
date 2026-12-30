"""`PolicyGuard.for_agent`: result events in the monitor's output, as the agent sees them.

A listed next action that is a result event is dropped, since the agent cannot call it. An
accepted path is kept even when it starts with a result event, with that event named by the
tool that reports it: the path is the explanation of when the refused call becomes possible.
"""

from src.guard import PolicyGuard


class _Mapper:
    result_of = {"customer_identified": "get_customer_by_phone"}

    def request(self, text):
        return []

    def call(self, name, args):
        return None

    def results(self, name, args, output):
        return []


FEEDBACK = """\
## Valid next actions now
- customer_identified() [labels: Identified]
- get_bills_for_customer() [labels: Bills]
- End

## When get_bills_for_customer can still happen (example sequences that would be accepted)
get_bills_for_customer becomes possible after 1 other event(s) at the earliest. For example:
1. customer_identified() [labels: Identified] -> get_bills_for_customer() [labels: Bills]
2. get_bills_for_customer() [labels: Bills] -> customer_identified() [labels: Identified]"""


def test_listed_result_events_are_dropped_and_paths_kept():
    text = PolicyGuard({}, _Mapper()).for_agent(FEEDBACK)
    assert "- customer_identified()" not in text
    assert "- get_bills_for_customer() [labels: Bills]" in text
    assert ("1. a get_customer_by_phone result showing () [labels: Identified] -> "
            "get_bills_for_customer() [labels: Bills]") in text
    assert ("2. get_bills_for_customer() [labels: Bills] -> a get_customer_by_phone result "
            "showing () [labels: Identified]") in text
