"""Tests for naming.py — pure text normalisation join keys."""

import hashlib
import unittest

from naming import content_hash, jaccard, name_norm, title_norm, token_subset, url_norm


class TestNameNorm(unittest.TestCase):
    def test_folds_case_punctuation_and_legal_suffix_to_one_key(self):
        self.assertEqual(name_norm("Fortinet, Inc."), "fortinet")
        self.assertEqual(name_norm("FORTINET"), "fortinet")

    def test_strips_punctuated_legal_suffixes(self):
        cases = [
            ("Acme B.V.", "acme"),
            ("Acme b.v", "acme"),
            ("Acme N.V.", "acme"),
            ("Acme Inc.", "acme"),
        ]
        for raw, want in cases:
            with self.subTest(raw=raw):
                self.assertEqual(name_norm(raw), want)

    def test_strips_every_listed_suffix_as_whole_token(self):
        suffixes = [
            "inc",
            "corp",
            "corporation",
            "ltd",
            "limited",
            "llc",
            "plc",
            "gmbh",
            "bv",
            "nv",
            "sa",
            "ag",
            "co",
            "company",
            "oy",
            "ab",
            "as",
        ]
        for suffix in suffixes:
            with self.subTest(suffix=suffix):
                self.assertEqual(name_norm(f"Acme {suffix}"), "acme")

    def test_strips_stacked_suffixes_repeatedly(self):
        self.assertEqual(name_norm("Acme Holdings Ltd Co"), "acme holdings")

    def test_keeps_non_suffix_trailing_words(self):
        self.assertEqual(name_norm("Kaspersky Lab"), "kaspersky lab")

    def test_suffix_stripping_is_whole_token_only(self):
        self.assertEqual(name_norm("Incentro"), "incentro")
        self.assertEqual(name_norm("Cisco"), "cisco")
        self.assertEqual(name_norm("Visa"), "visa")

    def test_suffix_only_input_degrades_to_empty(self):
        self.assertEqual(name_norm("Corp"), "")

    def test_blank_input_is_empty(self):
        self.assertEqual(name_norm(""), "")
        self.assertEqual(name_norm("  "), "")

    def test_non_alphanumeric_runs_become_single_spaces(self):
        self.assertEqual(name_norm("CVE-2026-1234"), "cve 2026 1234")
        self.assertEqual(name_norm("Palo   Alto -- Networks"), "palo alto networks")

    def test_underscores_separate_tokens(self):
        self.assertEqual(name_norm("Acme_Inc"), "acme")
        self.assertEqual(name_norm("Acme_Ltd_Holdings"), "acme ltd holdings")

    def test_diacritics_fold_to_ascii_letters(self):
        self.assertEqual(name_norm("Kaspérsky Lab"), "kaspersky lab")
        self.assertEqual(name_norm("Ångström AB"), "angstrom")

    def test_compatibility_characters_fold_to_their_ascii_equivalents(self):
        self.assertEqual(name_norm("\ufb01rewall"), "firewall")

    def test_keeps_non_latin_alphanumerics(self):
        self.assertEqual(name_norm("Лаборатория"), "лаборатория")


class TestTitleNorm(unittest.TestCase):
    def test_word_order_does_not_change_the_key(self):
        a = title_norm("Fortinet patches critical FortiOS flaw")
        b = title_norm("Critical FortiOS flaw patches Fortinet")
        self.assertEqual(a, b)
        self.assertEqual(a, "critical flaw fortinet fortios patches")

    def test_tokens_are_sorted_and_deduplicated(self):
        self.assertEqual(title_norm("zeta alpha zeta beta"), "alpha beta zeta")

    def test_punctuation_becomes_a_separator(self):
        self.assertEqual(
            title_norm("ransomware: hits acme's servers"),
            "acme hits ransomware s servers",
        )

    def test_removes_every_stopword(self):
        stopwords = (
            "a an and are as at be by for from has in is it its of on or "
            "that the to was were will with"
        ).split()
        for word in stopwords:
            with self.subTest(word=word):
                self.assertEqual(title_norm(f"breach {word}"), "breach")

    def test_stopword_only_title_is_empty(self):
        self.assertEqual(title_norm("It is on the list"), "list")
        self.assertEqual(title_norm("and the to"), "")

    def test_empty_title_is_empty(self):
        self.assertEqual(title_norm(""), "")

    def test_stopword_removal_is_whole_token_only(self):
        self.assertEqual(title_norm("Aspen Ito"), "aspen ito")

    def test_underscores_separate_tokens(self):
        self.assertEqual(title_norm("acme_breach"), "acme breach")


class TestURLNorm(unittest.TestCase):
    def test_normalises_case_port_tracking_params_and_fragment(self):
        got = url_norm("HTTPS://Example.COM:443/Path/?utm_source=x&b=2&a=1#frag")
        self.assertEqual(got, "https://example.com/Path?a=1&b=2")

    def test_drops_only_tracking_query_parameters(self):
        dropped = [
            "utm_source",
            "utm_medium",
            "utm_anything",
            "fbclid",
            "gclid",
            "mc_cid",
            "mc_eid",
            "ref",
            "source",
        ]
        for name in dropped:
            with self.subTest(name=name):
                got = url_norm(f"https://a.com/x?{name}=v&id=7")
                self.assertEqual(got, "https://a.com/x?id=7")

    def test_keeps_lookalike_parameter_names(self):
        cases = ["utm", "referrer", "sources", "cid", "a_utm_source", "xref"]
        for name in cases:
            with self.subTest(name=name):
                got = url_norm(f"https://a.com/x?{name}=v")
                self.assertEqual(got, f"https://a.com/x?{name}=v")

    def test_tracking_parameter_names_match_case_insensitively(self):
        self.assertEqual(
            url_norm("https://a.com/x?UTM_Source=v&Ref=1"), "https://a.com/x"
        )

    def test_query_disappears_when_all_parameters_are_dropped(self):
        self.assertEqual(url_norm("https://a.com/x?utm_source=v"), "https://a.com/x")

    def test_keeps_blank_valued_parameters(self):
        self.assertEqual(url_norm("https://a.com/x?a="), "https://a.com/x?a=")

    def test_parameters_sort_by_name_only_keeping_repeat_value_order(self):
        self.assertEqual(url_norm("https://a.com/x?a=2&a=1"), "https://a.com/x?a=2&a=1")
        self.assertEqual(
            url_norm("https://a.com/x?b=1&a=2&a=1"), "https://a.com/x?a=2&a=1&b=1"
        )

    def test_root_path_keeps_its_slash(self):
        self.assertEqual(url_norm("https://a.com/"), "https://a.com/")

    def test_strips_exactly_one_trailing_slash(self):
        self.assertEqual(url_norm("https://a.com/a//"), "https://a.com/a/")
        self.assertEqual(url_norm("https://a.com/a/"), "https://a.com/a")
        self.assertEqual(url_norm("https://a.com//"), "https://a.com/")

    def test_missing_path_stays_missing(self):
        self.assertEqual(url_norm("https://a.com"), "https://a.com")

    def test_drops_only_the_default_port_for_the_scheme(self):
        cases = [
            ("http://a.com:80/x", "http://a.com/x"),
            ("https://a.com:443/x", "https://a.com/x"),
            ("https://a.com:80/x", "https://a.com:80/x"),
            ("http://a.com:443/x", "http://a.com:443/x"),
            ("http://a.com:8080/x", "http://a.com:8080/x"),
            ("http://a.com:0/x", "http://a.com:0/x"),
        ]
        for raw, want in cases:
            with self.subTest(raw=raw):
                self.assertEqual(url_norm(raw), want)

    def test_preserves_path_case_and_userinfo(self):
        got = url_norm("HTTP://User:Pass@A.com/MixedCase/Page")
        self.assertEqual(got, "http://User:Pass@a.com/MixedCase/Page")

    def test_ipv6_hosts_keep_their_brackets(self):
        cases = [
            ("https://[2001:DB8::1]/x", "https://[2001:db8::1]/x"),
            ("https://[2001:db8::1]:443/x", "https://[2001:db8::1]/x"),
            ("https://[::1]:8080/x", "https://[::1]:8080/x"),
        ]
        for raw, want in cases:
            with self.subTest(raw=raw):
                self.assertEqual(url_norm(raw), want)

    def test_host_relative_url_normalises_without_a_host(self):
        self.assertEqual(url_norm("/a/b/?utm_source=x&b=1#frag"), "/a/b?b=1")

    def test_is_idempotent(self):
        urls = [
            "HTTPS://Example.COM:443/Path/?utm_source=x&b=2&a=1#frag",
            "https://[::1]:8080/x/",
            "HTTP://User:Pass@A.com/MixedCase/Page/",
            "https://a.com//",
            "/a/b/?b=1",
        ]
        for raw in urls:
            with self.subTest(raw=raw):
                once = url_norm(raw)
                self.assertEqual(url_norm(once), once)


class TestContentHash(unittest.TestCase):
    def test_is_a_stable_sha256_hex_digest(self):
        got = content_hash("Acme breached", "Attackers stole data.")
        self.assertEqual(got, content_hash("Acme breached", "Attackers stole data."))
        self.assertEqual(len(got), 64)
        self.assertTrue(all(c in "0123456789abcdef" for c in got))

    def test_differs_on_different_titles(self):
        a = content_hash("Acme breached", "same snippet")
        b = content_hash("Beta breached", "same snippet")
        self.assertNotEqual(a, b)

    def test_differs_on_different_snippets(self):
        a = content_hash("Acme breached", "first snippet")
        b = content_hash("Acme breached", "second snippet")
        self.assertNotEqual(a, b)

    def test_title_is_compared_through_title_norm(self):
        a = content_hash("Acme was breached!", "s")
        b = content_hash("BREACHED acme", "s")
        self.assertEqual(a, b)

    def test_snippet_whitespace_runs_collapse_and_strip(self):
        a = content_hash("t", "  Attackers   stole\n\tdata. ")
        b = content_hash("t", "Attackers stole data.")
        self.assertEqual(a, b)

    def test_title_and_snippet_fields_cannot_bleed_into_each_other(self):
        self.assertNotEqual(content_hash("ab", "c"), content_hash("a", "bc"))
        self.assertNotEqual(content_hash("xy", "z"), content_hash("x", "yz"))

    def test_digest_is_the_documented_sha256_of_the_joined_fields(self):
        payload = "acme breached\x1fAttackers stole data."
        self.assertEqual(
            content_hash("Acme was breached!", "Attackers stole data."),
            hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        )

    def test_payload_is_utf8_encoded(self):
        payload = "ünïcode\x1fcafé"
        self.assertEqual(
            content_hash("Ünïcode", "café"),
            hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        )

    def test_snippet_is_collapsed_before_it_is_truncated(self):
        padded = "a" + " " * 100 + "b" * 400
        self.assertEqual(content_hash("t", padded), content_hash("t", "a " + "b" * 400))

    def test_snippets_differing_only_past_400_chars_collide_by_design(self):
        head = "x" * 400
        self.assertEqual(content_hash("t", head + "A"), content_hash("t", head + "B"))

    def test_snippets_differing_at_the_400th_char_stay_distinct(self):
        head = "x" * 399
        self.assertNotEqual(
            content_hash("t", head + "A"), content_hash("t", head + "B")
        )

    def test_empty_inputs_hash(self):
        self.assertEqual(len(content_hash("", "")), 64)
        self.assertNotEqual(content_hash("", ""), content_hash("", "a"))


class TestJaccard(unittest.TestCase):
    def test_identical_titles_score_one(self):
        self.assertEqual(jaccard("Acme breach report", "Acme breach report"), 1.0)

    def test_word_order_and_repetition_do_not_matter(self):
        self.assertEqual(jaccard("acme acme breach", "breach acme"), 1.0)

    def test_disjoint_titles_score_zero(self):
        self.assertEqual(jaccard("Acme breach", "Zeta outage"), 0.0)

    def test_partial_overlap_is_the_token_set_ratio(self):
        self.assertEqual(jaccard("acme breach report", "breach report zeta"), 0.5)
        self.assertEqual(jaccard("acme breach", "acme breach zeta patch"), 0.5)

    def test_two_empty_titles_score_zero(self):
        self.assertEqual(jaccard("", ""), 0.0)
        self.assertEqual(jaccard("the and to", "of on it"), 0.0)

    def test_titles_are_compared_through_title_norm(self):
        self.assertEqual(jaccard("Acme Breach", "acme breach"), 1.0)
        self.assertEqual(jaccard("acme and breach", "acme breach"), 1.0)
        self.assertEqual(jaccard("acme, breach.", "acme breach"), 1.0)

    def test_one_empty_title_scores_zero(self):
        self.assertEqual(jaccard("", "Acme breach"), 0.0)
        self.assertEqual(jaccard("Acme breach", ""), 0.0)


class TestTokenSubset(unittest.TestCase):
    def test_strict_subset_is_true(self):
        self.assertTrue(token_subset("FortiOS", "Fortinet FortiOS"))

    def test_equal_token_sets_are_not_a_strict_subset(self):
        self.assertFalse(token_subset("Fortinet FortiOS", "Fortinet FortiOS"))
        self.assertFalse(token_subset("Fortinet, Inc.", "FORTINET"))

    def test_superset_direction_is_false(self):
        self.assertFalse(token_subset("Fortinet FortiOS", "FortiOS"))

    def test_partial_overlap_is_false(self):
        self.assertFalse(token_subset("Acme FortiOS", "Fortinet FortiOS"))

    def test_legal_suffixes_are_ignored_on_both_sides(self):
        self.assertTrue(token_subset("Fortinet Inc.", "Fortinet FortiOS Ltd"))

    def test_empty_token_sets_are_false(self):
        self.assertFalse(token_subset("", "Fortinet FortiOS"))
        self.assertFalse(token_subset("Corp", "Fortinet FortiOS"))
        self.assertFalse(token_subset("Fortinet", ""))
        self.assertFalse(token_subset("", ""))


if __name__ == "__main__":
    unittest.main()
