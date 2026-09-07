"""Tests for fingerprint.py — action deduplication keys."""

import os
import subprocess
import sys
import unittest

from fingerprint import fingerprint, normalize_action


class TestNormalizeActionTokenising(unittest.TestCase):

    def test_lowercases_and_sorts_tokens(self):
        self.assertEqual(normalize_action("Zebra Alpha"), "alpha zebra")

    def test_punctuation_becomes_a_separator(self):
        cases = [
            ("FortiOS.", "fortios"),
            ("multi-factor", "factor multi"),
            ("firewall,router", "firewall router"),
            ("(urgent)", "urgent"),
            ("host_name", "host name"),
        ]
        for text, want in cases:
            with self.subTest(text=text):
                self.assertEqual(normalize_action(text), want)

    def test_dot_between_digits_is_preserved(self):
        self.assertEqual(normalize_action("upgrade 7.4.7"), "7.4.7 upgrade")

    def test_dot_not_between_digits_is_dropped(self):
        cases = [
            ("7.", "7"),
            (".7", "7"),
            ("7.4.", "7.4"),
            ("v.7", "7 v"),
            ("7.x", "7 x"),
        ]
        for text, want in cases:
            with self.subTest(text=text):
                self.assertEqual(normalize_action(text), want)

    def test_different_versions_do_not_collide(self):
        self.assertNotEqual(
            normalize_action("upgrade 7.4.7"), normalize_action("upgrade 7.4.9")
        )

    def test_empty_string_normalises_to_empty(self):
        self.assertEqual(normalize_action(""), "")

    def test_whitespace_only_matches_empty(self):
        self.assertEqual(normalize_action("   \t\n  "), normalize_action(""))

    def test_unicode_input_does_not_raise(self):
        self.assertEqual(normalize_action("Café — naïve"), "café naïve")


class TestNormalizeActionVerbMood(unittest.TestCase):

    def test_verb_variants_collapse_to_canonical_form(self):
        cases = [
            ("apply", "apply"),
            ("applies", "apply"),
            ("applied", "apply"),
            ("deploy", "apply"),
            ("deploys", "apply"),
            ("deployed", "apply"),
            ("install", "apply"),
            ("installs", "apply"),
            ("installed", "apply"),
            ("patch", "apply"),
            ("patches", "apply"),
            ("patched", "apply"),
            ("check", "verify"),
            ("checks", "verify"),
            ("checked", "verify"),
            ("verify", "verify"),
            ("verifies", "verify"),
            ("verified", "verify"),
            ("confirm", "verify"),
            ("confirms", "verify"),
            ("confirmed", "verify"),
            ("validate", "verify"),
            ("validates", "verify"),
            ("monitor", "monitor"),
            ("monitors", "monitor"),
            ("monitored", "monitor"),
            ("watch", "monitor"),
            ("watches", "monitor"),
            ("watched", "monitor"),
            ("review", "assess"),
            ("reviews", "assess"),
            ("reviewed", "assess"),
            ("assess", "assess"),
            ("assesses", "assess"),
            ("assessed", "assess"),
            ("audit", "assess"),
            ("audits", "assess"),
            ("audited", "assess"),
            ("disable", "disable"),
            ("disables", "disable"),
            ("disabled", "disable"),
            ("block", "disable"),
            ("blocks", "disable"),
            ("blocked", "disable"),
            ("restrict", "disable"),
            ("restricts", "disable"),
            ("restricted", "disable"),
            ("rotate", "rotate"),
            ("rotates", "rotate"),
            ("rotated", "rotate"),
            ("reset", "rotate"),
            ("resets", "rotate"),
        ]
        for token, want in cases:
            with self.subTest(token=token):
                self.assertEqual(normalize_action(token), want)

    def test_unmapped_words_are_left_alone(self):
        cases = ["appliance", "deployment", "checklist", "blocker", "validated"]
        for token in cases:
            with self.subTest(token=token):
                self.assertEqual(normalize_action(token), token)

    def test_verify_and_check_collapse(self):
        self.assertEqual(
            normalize_action("Verify your backups"),
            normalize_action("Check your backups"),
        )

    def test_monitor_and_watch_collapse(self):
        self.assertEqual(
            normalize_action("Monitor for exploitation"),
            normalize_action("Watch for exploitation"),
        )


class TestNormalizeActionStopwords(unittest.TestCase):

    def test_stopwords_are_dropped(self):
        stopwords = [
            "a",
            "an",
            "and",
            "any",
            "are",
            "as",
            "at",
            "be",
            "by",
            "for",
            "from",
            "if",
            "immediately",
            "in",
            "is",
            "it",
            "its",
            "now",
            "of",
            "on",
            "or",
            "please",
            "should",
            "that",
            "the",
            "their",
            "to",
            "you",
            "your",
            "with",
        ]
        for word in stopwords:
            with self.subTest(word=word):
                self.assertEqual(normalize_action("firewall " + word), "firewall")

    def test_non_stopwords_survive(self):
        self.assertEqual(normalize_action("firewall today"), "firewall today")

    def test_sentence_of_only_stopwords_normalises_to_empty(self):
        self.assertEqual(normalize_action("Please do it now."), "do")
        self.assertEqual(normalize_action("Please be on it now."), "")

    def test_repeated_tokens_appear_once(self):
        self.assertEqual(
            normalize_action("patch patch the FortiOS patch"), "apply fortios"
        )

    def test_reworded_remediation_collapses(self):
        self.assertEqual(
            normalize_action("Patch FortiOS to 7.4.7 immediately"),
            normalize_action("Immediately apply the FortiOS 7.4.7 patch"),
        )

    def test_different_patch_versions_stay_distinct(self):
        self.assertNotEqual(
            normalize_action("Patch FortiOS to 7.4.7"),
            normalize_action("Patch FortiOS to 7.4.9"),
        )


class TestFingerprint(unittest.TestCase):

    def test_is_sixty_four_lowercase_hex_characters(self):
        digest = fingerprint("Patch FortiOS to 7.4.7 immediately")

        self.assertEqual(len(digest), 64)
        self.assertTrue(all(char in "0123456789abcdef" for char in digest))

    def test_is_the_sha256_of_the_normalised_text(self):
        self.assertEqual(
            fingerprint("Patch FortiOS to 7.4.7 immediately"),
            "95a9ec8cdd62bccf8a07f56ca2c3835c73bc88e76a3e34f63da99d8850ac2802",
        )

    def test_empty_input_has_a_stable_digest(self):
        self.assertEqual(
            fingerprint(""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        )
        self.assertEqual(fingerprint("   "), fingerprint(""))

    def test_is_deterministic_across_calls(self):
        self.assertEqual(
            fingerprint("Rotate the VPN keys"), fingerprint("Rotate the VPN keys")
        )

    def test_rewordings_share_a_fingerprint(self):
        self.assertEqual(
            fingerprint("Patch FortiOS to 7.4.7 immediately"),
            fingerprint("Immediately apply the FortiOS 7.4.7 patch"),
        )

    def test_different_versions_have_different_fingerprints(self):
        self.assertNotEqual(
            fingerprint("Patch FortiOS to 7.4.7"), fingerprint("Patch FortiOS to 7.4.9")
        )

    def test_unicode_input_does_not_raise(self):
        self.assertEqual(len(fingerprint("Réinitialiser — 密码")), 64)


class TestNormalizeActionVersionTokens(unittest.TestCase):

    def test_only_dots_are_preserved_between_digits(self):
        cases = ["7-4", "7_4", "7:4", "7,4", "7/4", "7+4", "7 4", "7|4"]
        for text in cases:
            with self.subTest(text=text):
                self.assertEqual(normalize_action(text), "4 7")

    def test_dot_needs_a_digit_on_each_side(self):
        cases = [
            ("x.y", "x y"),
            ("7..4", "4 7"),
            ("7 . 4", "4 7"),
            ("7. 4", "4 7"),
            ("7 .4", "4 7"),
        ]
        for text, want in cases:
            with self.subTest(text=text):
                self.assertEqual(normalize_action(text), want)

    def test_two_versions_in_one_sentence_both_survive(self):
        self.assertEqual(
            normalize_action("Upgrade to 10.2.1 and 9.8.7"), "10.2.1 9.8.7 upgrade"
        )

    def test_every_neighbouring_patch_level_stays_distinct(self):
        normalised = {normalize_action(f"patch to 7.4.{last}") for last in range(10)}

        self.assertEqual(len(normalised), 10)

    def test_multi_digit_version_segments_are_not_truncated(self):
        self.assertNotEqual(
            normalize_action("patch to 7.4.7"), normalize_action("patch to 7.4.70")
        )


class TestNormalizeActionExactOutput(unittest.TestCase):

    def test_canonical_example_normalises_to_an_exact_token_string(self):
        self.assertEqual(
            normalize_action("Patch FortiOS to 7.4.7 immediately"),
            "7.4.7 apply fortios",
        )
        self.assertEqual(
            normalize_action("Immediately apply the FortiOS 7.4.7 patch"),
            "7.4.7 apply fortios",
        )

    def test_tokens_are_fully_sorted_not_merely_grouped(self):
        self.assertEqual(
            normalize_action("echo delta charlie bravo alpha"),
            "alpha bravo charlie delta echo",
        )

    def test_digits_sort_ahead_of_letters(self):
        self.assertEqual(normalize_action("alpha 7"), "7 alpha")

    def test_case_is_folded_before_the_verb_map_is_applied(self):
        cases = [("PATCH", "apply"), ("Watched", "monitor"), ("ReSeTs", "rotate")]
        for text, want in cases:
            with self.subTest(text=text):
                self.assertEqual(normalize_action(text), want)

    def test_case_is_folded_before_stopwords_are_dropped(self):
        self.assertEqual(normalize_action("Firewall THE Router"), "firewall router")

    def test_case_variants_of_one_word_deduplicate(self):
        self.assertEqual(normalize_action("Firewall firewall FIREWALL"), "firewall")

    def test_lowercasing_does_not_casefold_characters(self):
        self.assertEqual(normalize_action("Straße"), "straße")

    def test_punctuation_only_input_normalises_to_empty(self):
        for text in ["!!!", "--- ***", ".", "...", "  -  "]:
            with self.subTest(text=text):
                self.assertEqual(normalize_action(text), "")

    def test_a_lone_stopword_normalises_to_empty(self):
        self.assertEqual(normalize_action("The"), "")


class TestFingerprintTracksNormalisation(unittest.TestCase):

    corpus = [
        "Patch FortiOS to 7.4.7 immediately",
        "Immediately apply the FortiOS 7.4.7 patch",
        "Patch FortiOS to 7.4.9",
        "Verify your backups",
        "Check the backups",
        "Monitor for exploitation",
        "Watch for exploitation",
        "Rotate the VPN keys",
        "Reset the VPN keys",
        "Disable SMBv1",
        "",
        "   ",
    ]

    def test_two_actions_share_a_digest_exactly_when_they_normalise_alike(self):
        for left in self.corpus:
            for right in self.corpus:
                with self.subTest(left=left, right=right):
                    self.assertEqual(
                        normalize_action(left) == normalize_action(right),
                        fingerprint(left) == fingerprint(right),
                    )

    def test_distinct_actions_get_distinct_digests(self):
        actions = [
            "Patch FortiOS to 7.4.7",
            "Patch FortiOS to 7.4.9",
            "Rotate the VPN keys",
            "Disable SMBv1",
            "",
        ]

        self.assertEqual(len({fingerprint(action) for action in actions}), len(actions))


class TestFingerprintStabilityAcrossProcesses(unittest.TestCase):

    def test_digest_is_identical_under_different_hash_seeds(self):
        action = "Patch FortiOS to 7.4.7 and rotate the VPN keys now"
        script = f"import fingerprint; print(fingerprint.fingerprint({action!r}))"

        digests = set()
        for seed in ("0", "1", "2", "12345"):
            completed = subprocess.run(
                [sys.executable, "-c", script],
                cwd=os.path.dirname(os.path.abspath(__file__)),
                env={**os.environ, "PYTHONHASHSEED": seed},
                capture_output=True,
                text=True,
                check=True,
            )
            digests.add(completed.stdout.strip())

        self.assertEqual(len(digests), 1)


if __name__ == "__main__":
    unittest.main()
