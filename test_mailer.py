"""Tests for mailer.py — Mailgun delivery."""

import unittest
from unittest.mock import patch, MagicMock

from mailer import SendError, send_digest, send_one


def _cfg(to=None, from_addr="Digest <d@example.com>"):
    return {
        "mailgun": {"api_key": "key-123", "domain": "mail.example.com"},
        "email": {"to": to if to is not None else ["a@example.com"], "from": from_addr},
    }


def _response(status_code=200, text="", json_body=None):
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    resp.json.return_value = json_body or {"id": "<msg@example.com>"}
    return resp


class TestSendOne(unittest.TestCase):

    @patch("mailer.requests.post")
    def test_posts_to_the_eu_endpoint_with_the_message(self, mock_post):
        mock_post.return_value = _response()

        send_one(
            "key-123", "mail.example.com", "d@e.com", "a@e.com", "Subj", "<p>x</p>"
        )

        url = mock_post.call_args[0][0]
        self.assertEqual(url, "https://api.eu.mailgun.net/v3/mail.example.com/messages")
        self.assertEqual(mock_post.call_args[1]["auth"], ("api", "key-123"))
        data = mock_post.call_args[1]["data"]
        self.assertEqual(data["to"], "a@e.com")
        self.assertEqual(data["subject"], "Subj")
        self.assertEqual(data["html"], "<p>x</p>")

    @patch("mailer.requests.post")
    def test_raises_on_non_200(self, mock_post):
        mock_post.return_value = _response(status_code=401, text="Forbidden")

        with self.assertRaises(SendError) as ctx:
            send_one("k", "d", "f@e.com", "a@e.com", "S", "<p>x</p>")

        self.assertIn("401", str(ctx.exception))
        self.assertIn("a@e.com", str(ctx.exception))

    @patch("mailer.requests.post")
    def test_raises_when_the_request_itself_fails(self, mock_post):
        mock_post.side_effect = OSError("connection reset")

        with self.assertRaises(SendError):
            send_one("k", "d", "f@e.com", "a@e.com", "S", "<p>x</p>")


class TestSendDigest(unittest.TestCase):

    @patch("mailer.send_one")
    def test_sends_to_every_recipient(self, mock_send):
        send_digest(_cfg(to=["a@e.com", "b@e.com"]), "Subj", "<p>x</p>")

        recipients = [call[0][3] for call in mock_send.call_args_list]
        self.assertEqual(recipients, ["a@e.com", "b@e.com"])

    @patch("mailer.send_one")
    def test_accepts_a_bare_string_recipient(self, mock_send):
        send_digest(_cfg(to="solo@e.com"), "Subj", "<p>x</p>")

        self.assertEqual(mock_send.call_args[0][3], "solo@e.com")

    @patch("mailer.send_one")
    def test_defaults_the_from_address_to_the_domain(self, mock_send):
        cfg = _cfg()
        del cfg["email"]["from"]

        send_digest(cfg, "Subj", "<p>x</p>")

        self.assertEqual(mock_send.call_args[0][2], "digest@mail.example.com")

    @patch("mailer.send_one")
    def test_a_null_from_address_still_defaults_to_the_domain(self, mock_send):
        """A bare `from:` line in config.yaml parses to None, not to an absent key.

        `.get("from", default)` is defeated by it, requests drops a None form field,
        and Mailgun refuses a message with no sender — so the clients receive nothing
        while the run still records "ok".
        """
        cfg = _cfg()
        cfg["email"]["from"] = None

        send_digest(cfg, "Subj", "<p>x</p>")

        self.assertEqual(mock_send.call_args[0][2], "digest@mail.example.com")

    @patch("mailer.send_one")
    def test_attempts_every_recipient_even_when_one_fails(self, mock_send):
        mock_send.side_effect = [SendError("boom"), None, SendError("boom")]

        with self.assertRaises(SendError):
            send_digest(_cfg(to=["a@e.com", "b@e.com", "c@e.com"]), "S", "<p>x</p>")

        self.assertEqual(mock_send.call_count, 3)

    @patch("mailer.send_one")
    def test_error_names_only_the_failed_recipients(self, mock_send):
        mock_send.side_effect = [SendError("boom"), None]

        with self.assertRaises(SendError) as ctx:
            send_digest(_cfg(to=["bad@e.com", "good@e.com"]), "S", "<p>x</p>")

        self.assertIn("bad@e.com", str(ctx.exception))
        self.assertNotIn("good@e.com", str(ctx.exception))

    @patch("mailer.send_one")
    def test_returns_normally_when_all_succeed(self, mock_send):
        self.assertIsNone(send_digest(_cfg(to=["a@e.com"]), "S", "<p>x</p>"))


if __name__ == "__main__":
    unittest.main()
