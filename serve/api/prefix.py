"""The Strata shared-prefix hint for Chat Completions."""

REQUEST_KEY = object()  # Resolved token count in the engine's sampling dict.


def checked(value) -> dict | None:
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) not in (
            {"messages"}, {"message", "chars"}, {"tokens"}):
        raise ValueError('strata_prefix must be {"messages": K}, {"message": I, "chars": N}, or {"tokens": N}')
    for key, number in value.items():
        minimum = 0 if key == "message" else 1
        if type(number) is not int or number < minimum:
            raise ValueError(f"strata_prefix.{key} must be an integer of at least {minimum}")
    return value


def supported(engine) -> bool:
    return not getattr(engine, "batch", 0) and getattr(engine, "info", {}).get("prefix_pin") in (1, "1")
