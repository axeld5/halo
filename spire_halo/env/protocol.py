"""The headless engine's wire format: request lines, reply framing and the observation frame header.

A request is one JSON line on the engine's stdin. Each reply is a little-endian int32 byte count and a body;
a body that opens with int32 -1 carries a UTF-8 error message instead. Observation frames are binary
(`Observation.Serialize` in the engine); the other replies are UTF-8 JSON or text.
"""

import json
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

ERROR_SENTINEL = -1
# Observation frame layout for formats 19-29: a 34-int header, then per token 5 ints, its features and
# 2 privileged floats, then per candidate 5 ints and its features, then an int32-prefixed JSON label list.
FRAME_VERSIONS = range(19, 30)
HEADER_INTS = 34
TOKEN_INTS = 5
TOKEN_PRIVILEGED = 2
CANDIDATE_INTS = 5


class EngineError(RuntimeError):
    """The engine refused a request, exited, or sent a reply the client cannot read."""


class EngineTimeoutError(EngineError):
    """The engine sent no complete reply within the client's timeout; the process has been killed."""


class DecisionKind(IntEnum):
    """The kind of decision an observation frame asks for (header slot 1, the engine's `DecisionKind`)."""

    STUCK = 0
    COMBAT = 1
    CARD_SELECT = 2
    CARD_REWARD = 3
    BUNDLE = 4
    REWARDS = 5
    EVENT = 6
    REST_SITE = 7
    SHOP = 8
    TREASURE = 9
    MINIGAME = 10
    MAP = 11
    GAME_OVER = 12


@dataclass(frozen=True)
class FrameHeader:
    """The header fields of an observation frame that a rollout loop reads."""

    version: int
    decision: DecisionKind
    num_tokens: int
    num_actions: int
    done: bool
    victory: bool
    act: int
    floor: int
    hp: int
    max_hp: int
    in_combat: bool


def _feature_widths(version: int) -> tuple[int, int]:
    token_features = 30 if version >= 29 else 22 if version >= 27 else 20
    candidate_features = 20 if version >= 29 else 14 if version >= 26 else 12
    return token_features, candidate_features


def parse_frame_header(frame: bytes) -> FrameHeader:
    """Decode an observation frame's header; raises EngineError on a short frame or an unknown format."""
    if len(frame) < 4 * HEADER_INTS:
        raise EngineError(f"observation frame of {len(frame)} bytes is shorter than its {4 * HEADER_INTS}-byte header")
    header = struct.unpack_from(f"<{HEADER_INTS}i", frame)
    if header[0] not in FRAME_VERSIONS:
        raise EngineError(
            f"observation format {header[0]} is outside the supported {FRAME_VERSIONS.start}-{FRAME_VERSIONS.stop - 1}; "
            "rebuild Sts2Headless from the matching engine tree"
        )
    try:
        decision = DecisionKind(header[1])
    except ValueError as error:
        raise EngineError(
            f"observation frame names decision kind {header[1]}, which this client does not know"
        ) from error
    return FrameHeader(
        version=header[0],
        decision=decision,
        num_tokens=header[2],
        num_actions=header[3],
        done=bool(header[4]),
        victory=bool(header[5]),
        act=header[6],
        floor=header[7],
        hp=header[8],
        max_hp=header[9],
        in_combat=bool(header[11]),
    )


def parse_frame_labels(frame: bytes) -> list[str]:
    """Return the per-candidate labels a frame carries (empty unless the reset asked for labels).

    The labels are the engine's debug text (Chinese verbs and entry IDs); `state()["choices"]` is the
    structured form of the same candidates, in the same order.
    """
    header = parse_frame_header(frame)
    token_features, candidate_features = _feature_widths(header.version)
    offset = 4 * (
        HEADER_INTS
        + header.num_tokens * (TOKEN_INTS + token_features + TOKEN_PRIVILEGED)
        + header.num_actions * (CANDIDATE_INTS + candidate_features)
    )
    if len(frame) < offset + 4:
        raise EngineError(f"observation frame of {len(frame)} bytes ends before its label block at byte {offset}")
    (size,) = struct.unpack_from("<i", frame, offset)
    end = offset + 4 + size
    if size < 0 or end > len(frame):
        raise EngineError(f"observation frame label block claims {size} bytes past the frame's {len(frame)}")
    return json.loads(frame[offset + 4 : end].decode("utf-8")) if size else []


def encode_request(request: Mapping[str, Any]) -> bytes:
    """Encode one request as the engine reads it: a single UTF-8 JSON line."""
    return (json.dumps(request, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def unwrap_reply(body: bytes) -> bytes:
    """Return a reply body, or raise EngineError with the engine's message when it opens with the -1 sentinel."""
    if len(body) >= 4 and struct.unpack_from("<i", body)[0] == ERROR_SENTINEL:
        raise EngineError(body[4:].decode("utf-8", errors="replace"))
    return body
