"""Tests for the set-servo-id CLI helpers."""

from __future__ import annotations

import pytest

from xbox_soarm_teleop.cli.set_servo_id import (
    ServoBus,
    build_parser,
    change_servo_id,
    max_id_arg,
    scan_servo_ids,
    servo_id_arg,
    validate_args,
)


class _FakeSDK:
    COMM_SUCCESS = 0
    SMS_STS_ID = 5


class _FakePortHandler:
    def closePort(self) -> None:  # noqa: N802
        return None


class _FakePacketHandler:
    def __init__(self, responding_ids: dict[int, int]) -> None:
        self.responding_ids = dict(responding_ids)
        self.calls: list[tuple] = []

    def ping(self, servo_id: int):
        self.calls.append(("ping", servo_id))
        if servo_id in self.responding_ids:
            return self.responding_ids[servo_id], 0, 0
        return 0, 1, 0

    def unLockEprom(self, servo_id: int):  # noqa: N802
        self.calls.append(("unlock", servo_id))
        return 0, 0

    def write1ByteTxRx(self, servo_id: int, address: int, value: int):  # noqa: N802
        self.calls.append(("write1", servo_id, address, value))
        model = self.responding_ids.pop(servo_id)
        self.responding_ids[value] = model
        return 0, 0

    def LockEprom(self, servo_id: int):  # noqa: N802
        self.calls.append(("lock", servo_id))
        return 0, 0

    def getTxRxResult(self, result: int):  # noqa: N802
        return f"comm={result}"

    def getRxPacketError(self, error: int):  # noqa: N802
        return f"err={error}"


def _fake_bus(responding_ids: dict[int, int]) -> ServoBus:
    return ServoBus(
        sdk=_FakeSDK(),
        port_handler=_FakePortHandler(),
        packet_handler=_FakePacketHandler(responding_ids),
    )


def test_servo_id_arg_rejects_out_of_range() -> None:
    with pytest.raises(Exception):
        servo_id_arg("253")


def test_max_id_arg_rejects_zero() -> None:
    with pytest.raises(Exception):
        max_id_arg("0")


def test_validate_args_accepts_scan_mode() -> None:
    parser = build_parser()
    args = parser.parse_args(["--scan", "--max-id", "12"])
    validate_args(parser, args)


def test_validate_args_requires_old_and_new_id() -> None:
    parser = build_parser()
    args = parser.parse_args(["--old-id", "1"])
    with pytest.raises(SystemExit):
        validate_args(parser, args)


def test_scan_servo_ids_returns_responding_ids() -> None:
    bus = _fake_bus({2: 1540, 6: 1540})
    assert scan_servo_ids(bus, 6) == [(2, 1540), (6, 1540)]


def test_change_servo_id_rewrites_and_verifies() -> None:
    bus = _fake_bus({1: 1540})
    change_servo_id(bus, old_id=1, new_id=6)

    assert ("unlock", 1) in bus.packet_handler.calls
    assert ("write1", 1, 5, 6) in bus.packet_handler.calls
    assert ("lock", 6) in bus.packet_handler.calls
    assert bus.packet_handler.responding_ids == {6: 1540}


def test_change_servo_id_rejects_existing_target_id() -> None:
    bus = _fake_bus({1: 1540, 6: 1540})
    with pytest.raises(RuntimeError, match="already responds"):
        change_servo_id(bus, old_id=1, new_id=6)
