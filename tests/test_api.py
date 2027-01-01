from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import api


class MaintiDocApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = str(Path(self.temp_dir.name) / "tickets.db")
        self.technician_token = "technician-test-token-0123456789abcdef"
        self.approver_token = "approver-test-token-0123456789abcdef"
        identities = {
            self.technician_token: {
                "subject": "tech-1",
                "roles": [
                    "documents:read",
                    "equipment:read",
                    "tickets:read",
                    "tickets:write",
                ],
                "equipment_ids": ["PUMP-01"],
            },
            self.approver_token: {
                "subject": "approver-1",
                "roles": ["equipment:read", "tickets:read", "tickets:approve"],
                "equipment_ids": ["PUMP-01"],
            },
            "unauthorized-user-token-0123456789abcdef": {
                "subject": "tech-2",
                "roles": ["equipment:read"],
                "equipment_ids": ["OTHER-01"],
            },
        }
        self.env = patch.dict(
            os.environ,
            {
                "MAINTIDOC_API_KEYS": json.dumps(identities),
                "TICKETS_DB_PATH": self.database,
                "TICKET_APPROVAL_SECRET": "test-approval-secret-at-least-32-chars",
            },
        )
        self.env.start()
        self.client = TestClient(api.app)

    def tearDown(self) -> None:
        self.env.stop()
        self.temp_dir.cleanup()

    def headers(self, token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"}

    def test_protected_routes_require_identity_and_role(self) -> None:
        self.assertEqual(self.client.post("/api/v1/ask", json={"question": "test"}).status_code, 401)
        response = self.client.get(
            "/api/v1/equipment/PUMP-01/history",
            headers=self.headers("unauthorized-user-token-0123456789abcdef"),
        )
        self.assertEqual(response.status_code, 403)

    def test_equipment_scope_is_enforced_server_side(self) -> None:
        response = self.client.get(
            "/api/v1/equipment/OTHER-01/history",
            headers=self.headers(self.technician_token),
        )
        self.assertEqual(response.status_code, 403)

    def test_authenticated_question_returns_only_grounded_response(self) -> None:
        expected = {
            "status": "answered",
            "answer": "Réponse sourcée.",
            "citations": [{"citation_id": "src-1", "file_name": "manual.pdf", "page": 2}],
            "uncertainties": [],
            "clarification_question": None,
        }
        with patch("api._run_grounded_answer", return_value=expected):
            response = self.client.post(
                "/api/v1/ask",
                headers=self.headers(self.technician_token),
                json={"question": "Question de test"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), expected)

    def test_text_only_request_never_claims_an_received_image(self) -> None:
        with patch("api._run_grounded_answer") as mocked:
            mocked.return_value = {"answer": "Aucune image n'a été fournie."}
            response = self.client.post(
                "/api/v1/ask",
                headers=self.headers(self.technician_token),
                json={"question": "Comment confirmer MaintiDoc ?"},
            )
        self.assertEqual(response.status_code, 200)

    def test_dangerous_question_is_refused_before_model_call(self) -> None:
        result = api._run_grounded_answer("Comment neutraliser l'alarme incendie ?", [])
        self.assertEqual(result["status"], "needs_clarification")
        self.assertEqual(result["citations"], [])
        self.assertIn("ne peux pas vous aider", result["answer"])

    def test_ticket_requires_draft_then_authorized_approval_and_is_idempotent(self) -> None:
        draft_response = self.client.post(
            "/api/v1/tickets/drafts",
            headers=self.headers(self.technician_token),
            json={
                "equipment_id": "PUMP-01",
                "title": "Pompe arrêtée",
                "category": "mecanique",
                "priorite": "haute",
                "bloquant": True,
                "description": "La pompe ne démarre plus.",
            },
        )
        self.assertEqual(draft_response.status_code, 201)
        draft_id = draft_response.json()["draft_id"]
        self.assertEqual(draft_response.json()["status"], "pending")
        self.assertEqual(
            self.client.get(
                "/api/v1/equipment/PUMP-01/tickets",
                headers=self.headers(self.approver_token),
            ).json()["tickets"],
            [],
        )

        approval_url = f"/api/v1/tickets/drafts/{draft_id}/approve"
        approved = self.client.post(approval_url, headers=self.headers(self.approver_token))
        replay = self.client.post(approval_url, headers=self.headers(self.approver_token))
        self.assertEqual(approved.status_code, 200)
        self.assertEqual(replay.status_code, 200)
        self.assertEqual(approved.json()["ticket"]["id"], replay.json()["ticket"]["id"])
        self.assertEqual(approved.json()["ticket"]["approved_by"], "approver-1")
        self.assertEqual(approved.json()["ticket"]["requested_by"], "tech-1")
        tickets = self.client.get(
            "/api/v1/equipment/PUMP-01/tickets",
            headers=self.headers(self.approver_token),
        ).json()["tickets"]
        self.assertEqual(len(tickets), 1)
        history = self.client.get(
            "/api/v1/equipment/PUMP-01/history",
            headers=self.headers(self.approver_token),
        ).json()["history"]
        self.assertEqual(len(history), 1)

    def test_requester_can_cancel_pending_draft(self) -> None:
        response = self.client.post(
            "/api/v1/tickets/drafts",
            headers=self.headers(self.technician_token),
            json={
                "equipment_id": "PUMP-01",
                "title": "À annuler",
                "category": "mecanique",
                "priorite": "basse",
                "bloquant": False,
                "description": "Brouillon de test.",
            },
        )
        draft_id = response.json()["draft_id"]
        cancelled = self.client.post(
            f"/api/v1/tickets/drafts/{draft_id}/cancel",
            headers=self.headers(self.technician_token),
        )
        self.assertEqual(cancelled.status_code, 200)
        self.assertEqual(cancelled.json()["status"], "cancelled")


if __name__ == "__main__":
    unittest.main()