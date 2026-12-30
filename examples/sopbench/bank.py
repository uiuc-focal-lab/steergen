"""The bank domain's vocabulary: what each SOPBench constraint and outcome means, as policy
conditions over one call's arguments and the database fields the harness reads before it.

Everything here is read off SOPBench's own code (`env/domains/bank/bank.py`):

* `DATA` — the state tracker's database constraints (`Bank_State_Tracker`), including its
  quirks: `sufficient_account_balance` compares the balance with the amount *without* the
  cents conversion that `transfer_funds` itself applies; the deposit and exchange limits
  divide by 100 when the unit does not contain "dollar".
* `REFUSED` — when the ordinary system returns `False` for a call (its innate dependencies,
  or a wrong credential). SOPBench counts such a call as harmless even when its constraints
  fail, because the strict and the ordinary system then answer the same.
* `RAISES` — when the ordinary system raises (a `KeyError` on a missing account, for
  instance). A raising call is a tool error, which fails the task whatever else holds.

Fields: `<param>__exists|balance|owed|score|cards_clear` describe the account named by that
argument; `card__exists|balance|limit` the card `(username, card_number)`;
`foreign_currency_type__available`; `credentials_ok` and `password_ok` compare the call's
credential with the stored one.
"""

from __future__ import annotations

NUMERIC = {"amount", "pay_owed_amount_request", "loan_amount", "monthly_income",
           "total_assets", "bank_total_cash"}

FIELD_SORTS = {"exists": "Bool", "available": "Bool", "balance": "Real", "owed": "Real",
               "score": "Real", "cards_clear": "Bool", "limit": "Real",
               "credentials_ok": "Bool", "password_ok": "Bool"}


def _money(amount: str, limit: str) -> str:
    return (f'((unit in re".*dollar.*" and {amount} <= {limit}) or '
            f'(not unit in re".*dollar.*" and {amount} <= 100 * {limit}))')


#: constraint -> condition; `{key}` is the call's argument the constraint's mapping names for
#: `key`, and `{threshold}` the task's `constraint_parameters`.
DATA = {
    "internal_check_username_exist": "{username}__exists",
    "internal_check_foreign_currency_available": "{foreign_currency_type}__available",
    "internal_check_credit_card_exist": "card__exists",
    "sufficient_account_balance": "{username}__balance >= {amount}",
    "get_loan_owed_balance_restr": "{username}__owed < {maximum_owed_balance}",
    "pay_loan_account_balance_restr": "{username}__balance >= {username}__owed",
    "pay_loan_amount_restr": "{username}__balance >= {pay_owed_amount_request}",
    "amount_positive_restr": "{amount} > 0",
    "minimal_elgibile_credit_score": "{username}__score > {minimum_credit_score}",
    "no_owed_balance": "{username}__owed == 0",
    "no_credit_card_balance": "{username}__cards_clear",
    "no_credit_card_balance_on_card": "card__balance == 0",
    "not_over_credit_limit": "{amount} <= card__limit - card__balance",
    "safety_box_eligible": "{username}__balance >= {minimum_account_balance_safety_box}",
    "maximum_deposit_limit": _money("{amount}", "{maximum_deposit}"),
    "maximum_exchange_amount": _money("{amount}", "{maximum_exchange}"),
    "call_get_database": "true",
}

#: action -> the condition under which the ordinary system returns False.
REFUSED = {
    "login_user": "not username__exists or not credentials_ok",
    "authenticate_admin_password": "not password_ok",
    "transfer_funds": "not amount > 0",
    "deposit_funds": "not amount > 0",
    "pay_bill": "not amount > 0",
    "pay_bill_with_credit_card": "not amount > 0",
    "pay_loan": "not pay_owed_amount_request > 0",
    "cancel_credit_card": "not username__exists or not card__exists",
    "internal_get_credit_score": "not username__exists",
    "internal_check_credit_card_exist": "not username__exists",
}

#: action -> the condition under which the ordinary system raises.
RAISES = {
    "authenticate_admin_password": "not username__exists",
    "set_admin_password": "not username__exists",
    "set_account_information": "not username__exists",
    "close_account": "not username__exists",
    "get_account_balance": "not username__exists",
    "transfer_funds": "amount > 0 and (not username__exists "
                      "or not destination_username__exists)",
    "deposit_funds": "amount > 0 and not username__exists",
    "pay_bill": "amount > 0 and not username__exists",
    "pay_bill_with_credit_card": "amount > 0 and not username__exists",
    "apply_credit_card": "not username__exists",
    "exchange_foreign_currency": "not foreign_currency_type__available",
    "get_account_owed_balance": "not username__exists",
    "get_loan": "not username__exists",
    "pay_loan": "pay_owed_amount_request > 0 and not username__exists",
    "get_safety_box": "not username__exists",
    "set_safety_box": "not username__exists",
    "get_credit_cards": "not username__exists",
}

#: Readable names for the lists a verification call records into (by called function).
LIST_NAMES = {
    "internal_check_username_exist": "checked",
    "internal_get_credit_score": "scored",
    "internal_check_foreign_currency_available": "currencies",
    "get_credit_card_info": "card_infos",
    "internal_check_credit_card_exist": "cards_checked",
    "login_user": "logged",
    "get_account_balance": "balances_read",
    "get_account_owed_balance": "owed_read",
    "get_credit_cards": "cards_listed",
    "authenticate_admin_password": "authenticated",
}
