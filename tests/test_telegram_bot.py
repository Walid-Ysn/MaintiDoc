from __future__ import annotations

import unittest

from telegram_bot import build_application


class TelegramBotTests(unittest.TestCase):
    def test_registers_all_roadmap_commands(self) -> None:
        application = build_application("123456:dummy-test-token")
        registered = {
            command
            for handlers in application.handlers.values()
            for handler in handlers
            for command in getattr(handler, "commands", set())
        }
        self.assertTrue(
            {"start", "ask", "analyze", "history", "tickets", "create_ticket", "approve", "cancel"}
            <= registered
        )


if __name__ == "__main__":
    unittest.main()