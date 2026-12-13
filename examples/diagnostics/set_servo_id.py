#!/usr/bin/env python3
"""Compatibility wrapper for the packaged servo-ID CLI.

Prefer ``uv run set-servo-id`` for normal use.
"""

from xbox_soarm_teleop.cli.set_servo_id import main

if __name__ == "__main__":
    raise SystemExit(main())
