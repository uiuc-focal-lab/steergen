"""AgentSpec (Wang, Poskitt and Sun, "AgentSpec: Customizable Runtime Enforcement for Safe and
Reliable LLM Agents", ICSE 2026, arXiv:2503.18666) as a baseline on our agent loop.

AgentSpec's code (github.com/haoyuwang99/AgentSpec, commit e6fa390) carries no license, so none
of it is copied here; its semantics are reimplemented from that code, each piece citing the
file it follows:

- `rules`: a rule is `rule @<id> / trigger <event> / check <predicate>+ / enforce
  <enforcement>+ / end` (`src/spec_lang/AgentSpec.g4`). It is triggered when the event is the
  tool's name or `any` (`src/rule.py::Rule.triggered`), and fires when every predicate holds
  (`src/interpreter.py::enterCheckClause`).
- `predicates`: a predicate is a Python function `f(user_input, tool_input,
  intermediate_steps) -> bool`, True when the call violates the requirement
  (`src/rules/llm/generate.py`). Here the functions an LLM wrote are run in a restricted
  namespace, with a time limit.
- `guard`: before every tool call, each triggered rule is checked; `stop` replaces the
  planned action with the agent's finish (`src/enforcement.py::Stop`), so the episode ends.
- `generate`: rules are written by an LLM, as the paper's evaluation does: OpenAI o1, the
  prompt of `src/rules/llm/generate.py` (the agent, its tools, example predicates), one rule
  per requirement, and the rule always enforced with `stop` (`AgentSpecRule.to_rule_str`).
"""
