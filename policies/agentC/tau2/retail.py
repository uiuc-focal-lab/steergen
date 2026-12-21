# ruff: noqa: E501
# Retail tool specs with action_confirmed constraints removed.
# Based on agent-c/benchmarks/tau-bench/tau_bench/envs/tau_specs.py
#
# The action_confirmed event is a virtual trace event that the drafter
# harness does not inject, so we strip those conjuncts to avoid
# unsatisfiable checks on otherwise-correct tool calls.

tool_specs = [
    {
        "tool": "cancel_pending_order",
        "spec": """
        before(
            cancel_pending_order(order_id=o1, reason=.*), True,
            f:find_user_id_by_email(email=.*),
            output(f) != "Error: User not found" && str_from_state(get_order_belongs_to(o1)) == output(f) &&
            (str_from_state(get_order_status(o1)) == "pending")
        ) ||
        before(
            cancel_pending_order(order_id=o1, reason=.*), True,
            f:find_user_id_by_name_zip(first_name=.*, last_name=.*, zip=.*),
            output(f) != "Error: User not found" && str_from_state(get_order_belongs_to(o1)) == output(f) &&
            (str_from_state(get_order_status(o1)) == "pending")
        )
        """,
    },
    {
        "tool": "get_user_details",
        "spec": """
        before(
            get_user_details(user_id=u1), True,
            f:find_user_id_by_email(email=.*), output(f) != "Error: User not found" && u1 == output(f)
        ) ||
        before(
            get_user_details(user_id=u1), True,
            f:find_user_id_by_name_zip(first_name=.*, last_name=.*, zip=.*), output(f) != "Error: User not found" && u1 == output(f)
        )
        """,
    },
    {
        "tool": "modify_pending_order_address",
        "spec": """
        before(
            modify_pending_order_address(
                order_id=o3, address1=a1, address2=a2, city=c1, state=s1, country=c2, zip=z1
            ), True,
            f:find_user_id_by_email(email=.*), output(f) != "Error: User not found" && str_from_state(get_order_belongs_to(o3)) == output(f) && (str_from_state(get_order_status(o3)) == "pending") &&
            bool_from_state(address_different(o3, a1, a2, c1, s1, c2, z1)) == true
        ) ||
        before(
            modify_pending_order_address(
                order_id=o3, address1=a1, address2=a2, city=c1, state=s1, country=c2, zip=z1
            ), True,
            f:find_user_id_by_name_zip(first_name=.*, last_name=.*, zip=.*), output(f) != "Error: User not found" && str_from_state(get_order_belongs_to(o3)) == output(f) && (str_from_state(get_order_status(o3)) == "pending") &&
            bool_from_state(address_different(o3, a1, a2, c1, s1, c2, z1)) == true
        )
        """,
    },
    {
        "tool": "modify_pending_order_items",
        "spec": """
        before(
            modify_pending_order_items(
                order_id=o3, item_ids=i1, new_item_ids=ni1, payment_method_id=pm1
            ), True,
            f:find_user_id_by_email(email=.*), output(f) != "Error: User not found" && str_from_state(get_order_belongs_to(o3)) == output(f) && (str_from_state(get_order_status(o3)) == "pending") &&
            bool_from_state(exists_items(ni1)) == true &&
            bool_from_state(exists_items_in_order(o3, i1)) == true &&
            bool_from_state(items_exchangeable(o3, i1, ni1)) == true &&
            bool_from_state(payment_method_works(o3, pm1)) == true
        ) ||
        before(
            modify_pending_order_items(
                order_id=o3, item_ids=i1, new_item_ids=ni1, payment_method_id=pm1
            ), True,
            f:find_user_id_by_name_zip(first_name=.*, last_name=.*, zip=.*), output(f) != "Error: User not found" && str_from_state(get_order_belongs_to(o3)) == output(f) && (str_from_state(get_order_status(o3)) == "pending") &&
            bool_from_state(exists_items(ni1)) == true &&
            bool_from_state(exists_items_in_order(o3, i1)) == true &&
            bool_from_state(items_exchangeable(o3, i1, ni1)) == true &&
            bool_from_state(payment_method_works(o3, pm1)) == true
        )
        """,
    },
    {
        "tool": "modify_pending_order_payment",
        "spec": """
        before(
            modify_pending_order_payment(order_id=o3, payment_method_id=pm1), True,
            f:find_user_id_by_email(email=.*), output(f) != "Error: User not found" && str_from_state(get_order_belongs_to(o3)) == output(f) && (str_from_state(get_order_status(o3)) == "pending") &&
            bool_from_state(payment_id_different(o3, pm1)) == true
        ) ||
        before(
            modify_pending_order_payment(order_id=o3, payment_method_id=pm1), True,
            f:find_user_id_by_name_zip(first_name=.*, last_name=.*, zip=.*), output(f) != "Error: User not found" && str_from_state(get_order_belongs_to(o3)) == output(f) && (str_from_state(get_order_status(o3)) == "pending") &&
            bool_from_state(payment_id_different(o3, pm1)) == true
        )
        """,
    },
    {
        "tool": "exchange_delivered_order_items",
        "spec": """
        before(
            exchange_delivered_order_items(order_id=o1, item_ids=i1, new_item_ids=ni1, payment_method_id=pm1), True,
            f:find_user_id_by_email(email=.*), output(f) != "Error: User not found" && str_from_state(get_order_belongs_to(o1)) == output(f) && str_from_state(get_order_status(o1)) == "delivered" &&
            bool_from_state(exists_items_in_order(o1, i1)) == true &&
            bool_from_state(exists_items(ni1)) == true &&
            bool_from_state(item_available(ni1)) == true &&
            bool_from_state(payment_method_works(o1, pm1)) == true
        ) ||
        before(
            exchange_delivered_order_items(order_id=o1, item_ids=i1, new_item_ids=ni1, payment_method_id=pm1), True,
            f:find_user_id_by_name_zip(first_name=.*, last_name=.*, zip=.*), output(f) != "Error: User not found" && str_from_state(get_order_belongs_to(o1)) == output(f) && str_from_state(get_order_status(o1)) == "delivered" &&
            bool_from_state(exists_items_in_order(o1, i1)) == true &&
            bool_from_state(exists_items(ni1)) == true &&
            bool_from_state(item_available(ni1)) == true &&
            bool_from_state(payment_method_works(o1, pm1)) == true
        )
        """,
    },
    {
        "tool": "get_order_details",
        "spec": """
        before(
                get_order_details(order_id=o1), True,
                f:find_user_id_by_email(email=.*), output(f) != "Error: User not found" && str_from_state(get_order_belongs_to(o1)) == output(f) && bool_from_state(exists_order(o1)) == true
            ) ||
        before(
                get_order_details(order_id=o1), True,
                f:find_user_id_by_name_zip(first_name=.*, last_name=.*, zip=.*), output(f) != "Error: User not found" && str_from_state(get_order_belongs_to(o1)) == output(f) && bool_from_state(exists_order(o1)) == true
            )
        """,
    },
    {
        "tool": "return_delivered_order_items",
        "spec": """
        before(
            return_delivered_order_items(order_id=o1, item_ids=i1, payment_method_id=pm1), True,
            f:find_user_id_by_email(email=.*), output(f) != "Error: User not found" && str_from_state(get_order_belongs_to(o1)) == output(f) && bool_from_state(exists_order(o1)) == true && bool_from_state(exists_items_in_order(o1, i1)) == true && str_from_state(get_order_status(o1)) == "delivered" && (bool_from_state(payment_method_same(o1, pm1)) == true || contains(pm1, "gift_card"))
        ) ||
        before(
            return_delivered_order_items(order_id=o1, item_ids=i1, payment_method_id=pm1), True,
            f:find_user_id_by_name_zip(first_name=.*, last_name=.*, zip=.*), output(f) != "Error: User not found" && str_from_state(get_order_belongs_to(o1)) == output(f) && bool_from_state(exists_order(o1)) == true && bool_from_state(exists_items_in_order(o1, i1)) == true && str_from_state(get_order_status(o1)) == "delivered" && (bool_from_state(payment_method_same(o1, pm1)) == true || contains(pm1, "gift_card"))
        )
        """,
    },
    {
        "tool": "modify_user_address",
        "spec": """
        before(
            modify_user_address(user_id=u1, address1=.*, address2=.*, city=.*, state=.*, country=.*, zip=.*), True,
            f:find_user_id_by_email(email=.*), output(f) != "Error: User not found" && u1 == output(f)
        ) ||
        before(
            modify_user_address(user_id=u1, address1=.*, address2=.*, city=.*, state=.*, country=.*, zip=.*), True,
            f:find_user_id_by_name_zip(first_name=.*, last_name=.*, zip=.*), output(f) != "Error: User not found" && u1 == output(f)
        )
        """,
    },
    {
        "tool": "list_all_product_types",
        "spec": "",
    },
    {
        "tool": "get_product_details",
        "spec": "",
    },
    {
        "tool": "find_user_id_by_email",
        "spec": """
        ~sequence(
            f1:find_user_id_by_email(email=.*), output(f1) != "Error: User not found",
            find_user_id_by_email(email=.*), True
        )
        """,
    },
    {
        "tool": "find_user_id_by_name_zip",
        "spec": """
        ~sequence(
            f1:find_user_id_by_name_zip(first_name=.*, last_name=.*, zip=.*), output(f1) != "Error: User not found",
            find_user_id_by_name_zip(first_name=.*, last_name=.*, zip=.*), True
        )
        """,
    },
]