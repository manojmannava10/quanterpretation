from __future__ import annotations

import json
import platform

from quanterpretation import environment


def test_capture_describes_the_machine_without_naming_it():
    env = environment.capture()
    assert env["os"] and env["arch"] and env["python"]
    assert env["ram_bytes"] > 0
    assert platform.node() not in json.dumps(env)


def test_missing_tools_are_not_an_error():
    assert environment._command("definitely-not-a-real-command") is None
