"""Scan Feetech servo IDs or program a new ID for a single servo."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Any

MAX_SERVO_ID = 252
DEFAULT_BAUDRATE = 1_000_000


@dataclass
class ServoBus:
    """Connected Feetech servo bus."""

    sdk: Any
    port_handler: Any
    packet_handler: Any


def find_serial_port() -> str | None:
    """Find an available serial port for the servo bus."""
    import glob

    ports = glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*")
    return ports[0] if ports else None


def servo_id_arg(value: str) -> int:
    """Parse and validate a Feetech servo ID."""
    try:
        servo_id = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid servo id: {value!r}") from exc
    if not 0 <= servo_id <= MAX_SERVO_ID:
        raise argparse.ArgumentTypeError(f"servo id must be in [0, {MAX_SERVO_ID}]")
    return servo_id


def max_id_arg(value: str) -> int:
    """Parse and validate the highest ID to scan."""
    max_id = servo_id_arg(value)
    if max_id == 0:
        raise argparse.ArgumentTypeError("max scan id must be at least 1")
    return max_id


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI parser."""
    parser = argparse.ArgumentParser(
        description="Scan Feetech servo IDs or reprogram the ID of one attached servo",
    )
    parser.add_argument(
        "--port",
        type=str,
        default=None,
        help="Serial port for the servo bus (e.g., /dev/ttyACM0)",
    )
    parser.add_argument(
        "--baud",
        type=int,
        default=DEFAULT_BAUDRATE,
        help="Bus baud rate (default: 1000000)",
    )
    parser.add_argument(
        "--scan",
        action="store_true",
        help="Scan the bus for responding servo IDs instead of changing one",
    )
    parser.add_argument(
        "--max-id",
        type=max_id_arg,
        default=20,
        help="Highest servo ID to probe when using --scan (default: 20)",
    )
    parser.add_argument(
        "--old-id",
        type=servo_id_arg,
        default=None,
        help="Current servo ID to change",
    )
    parser.add_argument(
        "--new-id",
        type=servo_id_arg,
        default=None,
        help="New servo ID to program",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip the interactive confirmation prompt when changing an ID",
    )
    return parser


def validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Validate cross-argument constraints."""
    if args.scan:
        if args.old_id is not None or args.new_id is not None:
            parser.error("--scan cannot be combined with --old-id or --new-id")
        return

    if args.old_id is None or args.new_id is None:
        parser.error("changing a servo ID requires both --old-id and --new-id")


def connect_servo_bus(port: str, baud: int) -> ServoBus:
    """Open the serial port and create the low-level Feetech packet handler."""
    import scservo_sdk as scs
    from scservo_sdk import PortHandler, sms_sts

    port_handler = PortHandler(port)
    packet_handler = sms_sts(port_handler)

    if not port_handler.openPort():
        raise RuntimeError(f"failed to open serial port {port}")
    if not port_handler.setBaudRate(baud):
        port_handler.closePort()
        raise RuntimeError(f"failed to set baud rate to {baud}")

    return ServoBus(sdk=scs, port_handler=port_handler, packet_handler=packet_handler)


def close_servo_bus(bus: ServoBus) -> None:
    """Close the serial port, ignoring close errors."""
    try:
        bus.port_handler.closePort()
    except Exception:
        pass


def _status_text(bus: ServoBus, result: int, error: int) -> str:
    """Return a human-readable SDK status string."""
    details: list[str] = []
    if result != bus.sdk.COMM_SUCCESS:
        details.append(str(bus.packet_handler.getTxRxResult(result)))
    if error:
        details.append(str(bus.packet_handler.getRxPacketError(error)))
    return "; ".join(details) if details else "OK"


def _require_ok(bus: ServoBus, result: int, error: int, action: str) -> None:
    """Raise if an SDK operation did not succeed cleanly."""
    if result != bus.sdk.COMM_SUCCESS or error:
        raise RuntimeError(f"{action} failed: {_status_text(bus, result, error)}")


def scan_servo_ids(bus: ServoBus, max_id: int) -> list[tuple[int, int]]:
    """Return the responding IDs and model numbers on the bus."""
    found: list[tuple[int, int]] = []
    for servo_id in range(1, max_id + 1):
        model, result, error = bus.packet_handler.ping(servo_id)
        if result == bus.sdk.COMM_SUCCESS and error == 0:
            found.append((servo_id, model))
    return found


def change_servo_id(bus: ServoBus, old_id: int, new_id: int) -> None:
    """Change one servo from old_id to new_id and verify the result."""
    if old_id == new_id:
        raise RuntimeError("old and new servo IDs are the same")

    model, result, error = bus.packet_handler.ping(old_id)
    _require_ok(bus, result, error, f"ping current servo id {old_id}")

    _, result, error = bus.packet_handler.ping(new_id)
    if result == bus.sdk.COMM_SUCCESS and error == 0:
        raise RuntimeError(f"target servo id {new_id} already responds on the bus")

    result, error = bus.packet_handler.unLockEprom(old_id)
    _require_ok(bus, result, error, f"unlock EEPROM on servo id {old_id}")

    result, error = bus.packet_handler.write1ByteTxRx(old_id, bus.sdk.SMS_STS_ID, new_id)
    _require_ok(bus, result, error, f"write new servo id {new_id}")

    result, error = bus.packet_handler.LockEprom(new_id)
    _require_ok(bus, result, error, f"lock EEPROM on servo id {new_id}")

    verified_model, result, error = bus.packet_handler.ping(new_id)
    _require_ok(bus, result, error, f"verify new servo id {new_id}")

    if verified_model != model:
        raise RuntimeError(
            f"verification mismatch after reprogramming: expected model {model}, got {verified_model}"
        )


def _confirm_change(port: str, old_id: int, new_id: int) -> bool:
    """Prompt before changing the servo ID."""
    print("WARNING: Connect only the servo you intend to reprogram.")
    print("Changing the wrong ID on a populated bus is easy to do and hard to unwind.")
    response = input(f"Change servo ID {old_id} -> {new_id} on {port}? [y/N]: ").strip().lower()
    return response in {"y", "yes"}


def main() -> int:
    """Run the set-servo-id CLI."""
    parser = build_parser()
    args = parser.parse_args()
    validate_args(parser, args)

    port = args.port
    if port is None:
        port = find_serial_port()
        if port is None:
            print("ERROR: No serial port found.")
            print("Connect the adapter and try again, or specify: --port /dev/ttyACM0")
            return 1
        print(f"Auto-detected port: {port}")

    try:
        bus = connect_servo_bus(port, args.baud)
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 1

    try:
        if args.scan:
            print(f"Scanning IDs 1-{args.max_id} on {port} at {args.baud} baud...")
            found = scan_servo_ids(bus, args.max_id)
            if not found:
                print("No servos responded.")
                return 1
            print("Found servos:")
            for servo_id, model in found:
                print(f"  ID {servo_id}: model {model}")
            return 0

        assert args.old_id is not None
        assert args.new_id is not None

        if not args.yes and not _confirm_change(port, args.old_id, args.new_id):
            print("Cancelled.")
            return 1

        print(f"Programming servo on {port}: {args.old_id} -> {args.new_id}")
        change_servo_id(bus, args.old_id, args.new_id)
        print("Servo ID updated successfully.")
        print(f"Verify with: uv run set-servo-id --port {port} --scan --max-id {max(args.new_id, 20)}")
        return 0
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 1
    finally:
        close_servo_bus(bus)


if __name__ == "__main__":
    raise SystemExit(main())
