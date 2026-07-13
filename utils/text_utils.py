from __future__ import annotations


def clean_response(val: str) -> str:
    val = val.strip().rstrip(".,!?;:")
    prefixes = (
        "the character ", "the character's ", "the image shows ",
        "yes, ", "yes ",
    )
    if val.lower().startswith(prefixes):
        for prefix in [
            "the character has ", "the character is ", "the character's ",
            "the image shows ", "yes, the character has ", "yes, the character is ",
            "yes, ", "yes ",
        ]:
            if val.lower().startswith(prefix):
                val = val[len(prefix):].strip().rstrip(".,!?;:")
                break
    return val
