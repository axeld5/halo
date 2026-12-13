"""A stand-in for `Sts2Headless serve` that speaks its framing, for the client's unit tests.

Every request is echoed back as its JSON, except `close`, which exits 0, and `step` with one of the
actions in `MISBEHAVIOURS`, which makes the stand-in refuse, hang, stop mid-reply or exit.
"""

import json
import struct
import sys
import time

REFUSE, HANG, PARTIAL, EXIT = 900, 901, 902, 903
MISBEHAVIOURS = (REFUSE, HANG, PARTIAL, EXIT)
EXIT_CODE = 3
REFUSAL = "共 6 个候选，收到 900"


def _reply(out, body: bytes) -> None:
    out.write(struct.pack("<i", len(body)) + body)
    out.flush()


def main() -> None:
    out = sys.stdout.buffer
    for line in sys.stdin.buffer:
        request = json.loads(line)
        action = request.get("action") if request["op"] == "step" else None
        if request["op"] == "close":
            return
        if action == EXIT:
            sys.exit(EXIT_CODE)
        if action == HANG:
            time.sleep(60)
        elif action == PARTIAL:
            out.write(struct.pack("<i", 100) + b"abc")
            out.flush()
            time.sleep(60)
        elif action == REFUSE:
            _reply(out, struct.pack("<i", -1) + REFUSAL.encode("utf-8"))
        else:
            _reply(out, json.dumps(request, ensure_ascii=False).encode("utf-8"))


if __name__ == "__main__":
    main()
