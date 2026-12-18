import http.client
import json
import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

from serve.engine.mock import MockEngine
from serve.frontend import ChatTemplate
from serve.handler import serve
from serve.service import Service
from serve.util.text import ByteTokenizer
from serve.slop import SlopLog, _confidence, _runs, configure
from serve.prompt import PromptText
from serve.engine.guards import GuardSession


RULES = {"wordThresholds": [["velvet", 100]],
         "regexDefinitions": [{"name": "quiet", "pattern": "quiet", "flags": "i", "ppm": 0}],
         "ngramEntries": [{"normalizedTokens": ["velvet", "shadow"],
                           "normalizedNgram": "velvet shadow", "allowedPpm": 0}]}
REQUEST = {"model": "basalt", "messages": [{"role": "user", "content": "Tell a story."}],
           "max_tokens": 128, "reasoning": False}
STORY = "velvet shadow quiet velvet shadow quiet"


class ScoredMock(MockEngine):
    def __init__(self, tokenizer, script):
        super().__init__(tokenizer, script, max_context=16384)
        self.info = {"logprobs": 1, "raw_logit": 1}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        for token in super().generate(ids, max_new, sampling, cancel, embeddings):
            yield {"id": token, "logprob": -0.2, "raw_logit": 4.0, "top": []} if sampling.get("logprobs") else token


class SlopHttpTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        tok = ByteTokenizer()
        template = ChatTemplate.from_file(Path(__file__).resolve().parents[1] / "chat_template.jinja")
        self.service = Service(MockEngine(tok, STORY, max_context=16384), tok, template)
        self.service.slop_log_dir = self.directory.name
        self.server = serve(self.service, port=0)
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.directory.cleanup()

    def post(self, request):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        try:
            connection.request("POST", "/v1/chat/completions", json.dumps(request), {"Content-Type": "application/json"})
            response = connection.getresponse()
            raw = response.read().decode()
            if response.getheader("Content-Type", "").startswith("text/event-stream"):
                return response.status, [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: {")]
            return response.status, json.loads(raw)
        finally:
            connection.close()

    def read_summary(self, metadata):
        self.assertEqual(metadata["status"], "complete")
        run = Path(self.directory.name).resolve()
        summary = (run / metadata["files"]["summary"]).resolve()
        events = (run / metadata["files"]["events"]).resolve()
        self.assertTrue(summary.is_relative_to(run))
        self.assertTrue(events.is_relative_to(run))
        return json.loads(summary.read_text()), [json.loads(line) for line in events.read_text().splitlines()]

    def test_disabled_is_identical_and_writes_nothing(self):
        code, default = self.post(REQUEST)
        self.assertEqual(code, 200, default)
        code, disabled = self.post({**REQUEST, "slop_log": False})
        self.assertEqual(code, 200, disabled)
        self.assertEqual(default["choices"], disabled["choices"])
        self.assertNotIn("slop_log", default)
        self.assertNotIn("slop_log", disabled)
        self.assertEqual(list(Path(self.directory.name).iterdir()), [])

    def test_json_and_sse_report_files_and_equal_published_counts(self):
        option = {"rules": RULES, "discover_ngrams": [2, 3], "min_occurrences": 2}
        code, collected = self.post({**REQUEST, "slop_log": option})
        self.assertEqual(code, 200, collected)
        first, events = self.read_summary(collected["slop_log"])
        code, chunks = self.post({**REQUEST, "slop_log": option, "stream": True})
        self.assertEqual(code, 200, chunks)
        final = [chunk["slop_log"] for chunk in chunks if "slop_log" in chunk]
        self.assertEqual(len(final), 1)
        self.assertEqual(chunks[-1]["slop_log"], final[0])
        second, _ = self.read_summary(final[0])
        self.assertEqual(first["words"], 6)
        self.assertEqual(second["words"], first["words"])
        rows = {(row["kind"], row["key"]): row for row in first["rules"]}
        self.assertEqual(rows[("word", "velvet")]["final"], 2)
        self.assertAlmostEqual(rows[("word", "velvet")]["final_ppm"], 2_000_000 / 6)
        self.assertEqual(rows[("regex", "quiet")]["final"], 2)
        self.assertEqual(rows[("ngram", "velvet shadow")]["final"], 2)
        self.assertEqual(rows[("ngram", "shadow quiet")]["final"], 2)
        self.assertIn("discovery", rows[("ngram", "shadow quiet")]["sources"])
        self.assertAlmostEqual(rows[("ngram", "shadow quiet")]["attempted_ppm"], 2_000_000 / 6)
        self.assertAlmostEqual(rows[("ngram", "shadow quiet")]["window_ppm"], 2_000_000 / 5)
        self.assertTrue(events)

    def test_explicit_request_rejected_when_operator_disabled(self):
        self.service.slop_log_dir = None
        code, body = self.post({**REQUEST, "slop_log": True})
        self.assertGreaterEqual(code, 400, body)
        self.assertEqual(list(Path(self.directory.name).iterdir()), [])

    def test_confidence_is_private_and_excludes_reasoning_and_tool_calls(self):
        tok = ByteTokenizer()
        self.service.engine = ScoredMock(tok, 'hidden velvet</think>\n\nquiet velvet<tool_call>\n<function=write>\n<parameter=x>velvet</parameter>\n</function>\n</tool_call>')
        request = {**REQUEST, "reasoning": True, "slop_log": {"rules": RULES, "confidence_breaker": {"min_hits": 2}}}
        code, body = self.post(request)
        self.assertEqual(code, 200, body)
        summary, events = self.read_summary(body["slop_log"])
        word = next(row for row in summary["rules"] if row["kind"] == "word" and row["key"] == "velvet")
        self.assertEqual(word["final"], 1)
        self.assertGreater(summary["confidence_runs"], 0)
        self.assertTrue(any(event["kind"] == "confidence" for event in events))
        self.assertNotIn("logprobs", body["choices"][0])
        self.assertNotIn("raw_logit", json.dumps(body))

    def test_public_logprobs_coexist_with_private_confidence_scores(self):
        self.service.engine = ScoredMock(ByteTokenizer(), 'quiet velvet')
        code, body = self.post({**REQUEST, 'logprobs': True, 'top_logprobs': 0,
                                'slop_log': {'confidence_breaker': {'min_hits': 2}}})
        self.assertEqual(code, 200, body)
        self.assertTrue(body['choices'][0]['logprobs']['content'])
        self.assertNotIn('raw_logit', json.dumps(body))
        summary, _ = self.read_summary(body['slop_log'])
        self.assertGreater(summary['confidence_runs'], 0)

    def test_write_failure_returns_completed_story_and_incomplete_metadata(self):
        with patch.object(Path, 'replace', side_effect=OSError('disk full')):
            code, body = self.post({**REQUEST, 'slop_log': True})
        self.assertEqual(code, 200, body)
        self.assertEqual(body['choices'][0]['message']['content'], STORY)
        self.assertEqual(body['slop_log']['status'], 'incomplete')
        self.assertIn('error', body['slop_log'])
        self.assertNotIn('files', body['slop_log'])

    def test_worker_diagnostic_error_marks_report_incomplete_without_losing_story(self):
        def fail_on_finish(report, finish, usage):
            report.guard_result({'slopLogError': 'worker event budget exceeded'})
            return original(report, finish, usage)
        original = SlopLog.finish
        with patch.object(SlopLog, 'finish', fail_on_finish):
            code, body = self.post({**REQUEST, 'slop_log': True})
        self.assertEqual(code, 200, body)
        self.assertEqual(body['choices'][0]['message']['content'], STORY)
        self.assertEqual(body['slop_log']['status'], 'incomplete')
        self.assertIn('worker event budget exceeded', body['slop_log']['error'])
        self.assertNotIn('files', body['slop_log'])

    def test_operator_profile_is_used_by_true_and_advertised(self):
        profile = Path(self.directory.name) / 'rules.json'
        profile.write_text(json.dumps(RULES))
        report_dir = Path(self.directory.name) / 'reports'
        configure(self.service, str(report_dir), str(profile))
        connection = http.client.HTTPConnection('127.0.0.1', self.port, timeout=10)
        try:
            connection.request('GET', '/health')
            response = connection.getresponse()
            self.assertEqual(json.loads(response.read())['slop_log'], 1)
        finally:
            connection.close()
        code, body = self.post({**REQUEST, 'slop_log': True})
        self.assertEqual(code, 200, body)
        summary = json.loads((report_dir / body['slop_log']['files']['summary']).read_text())
        self.assertEqual(next(row['final'] for row in summary['rules'] if row['key'] == 'velvet'), 2)

    def test_mixed_raw_and_probability_thresholds_make_a_report(self):
        self.service.engine = ScoredMock(ByteTokenizer(), 'quiet velvet')
        option = {'confidence_breaker': {'min_hits': 2, 'lower': {'metric': 'raw_logit', 'value': 3},
                                         'upper': {'metric': 'probability', 'value': .99}}}
        code, body = self.post({**REQUEST, 'slop_log': option})
        self.assertEqual(code, 200, body)
        summary, events = self.read_summary(body['slop_log'])
        self.assertEqual(summary['confidence_runs'], 1)
        self.assertTrue(any(e['kind'] == 'confidence' and 4.0 in e['raw_logits'] for e in events))
        self.assertNotIn('raw_logit', json.dumps(body))

    def test_regex_variants_are_counted_below_threshold(self):
        tok = ByteTokenizer()
        self.service.engine = MockEngine(tok, 'quiet QUIET', max_context=16384)
        code, body = self.post({**REQUEST, "slop_log": {"rules": {"regexDefinitions": [
            {"name": "quiet", "pattern": "quiet", "flags": "i", "ppm": 999999}]}}})
        self.assertEqual(code, 200, body)
        summary, _ = self.read_summary(body["slop_log"])
        row = next(row for row in summary["rules"] if row["key"] == "quiet")
        self.assertEqual(row["final"], 2)
        self.assertEqual(row["variants"], {"quiet": 1, "QUIET": 1})

    def test_invalid_options_fail_before_report_creation(self):
        for option in ({"discover_ngrams": [1]}, {"min_occurrences": 0},
                       {"confidence_breaker": {"min_hits": 0}}, {"unknown": True}):
            with self.subTest(option=option):
                code, _ = self.post({**REQUEST, "slop_log": option, "stream": True})
                self.assertEqual(code, 400)
        self.assertEqual(list(Path(self.directory.name).iterdir()), [])

    def test_long_mock_story_counts_are_independent_of_chunking(self):
        report = SlopLog.create(self.service, {**REQUEST, 'slop_log': {
            'rules': {'wordThresholds': [['velvet', 100]]}, 'discover_ngrams': []}})
        for _ in range(100):
            report.content(('velvet ' + 'ordinary ' * 99), None)
        summary, events = self.read_summary(report.finish('length', {}))
        self.assertEqual(summary['words'], 10000)
        row = next(row for row in summary['rules'] if row['kind'] == 'word' and row['key'] == 'velvet')
        self.assertEqual((row['final'], row['attempted']), (100, 100))
        self.assertEqual(row['final_ppm'], 10000)
        self.assertEqual(len(events), 100)
        self.assertEqual(summary['finish_reason'], 'length')

    def test_guard_statistics_distinguish_replaced_from_published_and_confidence(self):
        rules = {"wordThresholds": [["bad", 0], ["ok", 1000000]]}
        request = {**REQUEST, "generation_guards": {"prose": rules},
                   "slop_log": {"confidence_breaker": {"min_hits": 2}}}
        self.service.engine.info = {"logprobs": 1, "raw_logit": 1}
        report = SlopLog.create(self.service, request)
        for index, char in enumerate('good ok '):
            report.content(char, {"id": index, "logprob": -0.2, "raw_logit": 3.0})
        report.guard_result({"slopSegments": ['good ok '], "slopRanges": [[0, 8]], "slopEvents": [
            {"kind": "word", "key": "bad", "attempted": True, "attempts": 1, "allowed": False, "replaced": True},
            {"kind": "word", "key": "ok", "attempted": True, "attempts": 0, "allowed": True, "replaced": False}]})
        summary, events = self.read_summary(report.finish('stop', {}))
        rows = {(row['kind'], row['key']): row for row in summary['rules']}
        self.assertEqual((rows[('word', 'bad')]['attempted'], rows[('word', 'bad')]['replaced'], rows[('word', 'bad')]['final']), (1, 1, 0))
        self.assertEqual((rows[('word', 'ok')]['attempted'], rows[('word', 'ok')]['allowed'], rows[('word', 'ok')]['final']), (1, 1, 1))
        self.assertEqual(summary['confidence_runs'], 1)
        self.assertTrue(any(event['kind'] == 'confidence' for event in events))

    def test_guard_thresholds_take_precedence_over_supplemental_rules(self):
        active = {'wordThresholds': [['velvet', 17]],
                  'regexDefinitions': [{'name': 'quiet', 'pattern': 'quiet', 'flags': 'i', 'ppm': 23}],
                  'ngramEntries': [{'normalizedTokens': ['velvet', 'shadow'],
                                    'normalizedNgram': 'velvet shadow', 'allowedPpm': 31}]}
        supplemental = {'wordThresholds': [['velvet', 800], ['other', 4]],
                        'regexDefinitions': [{'name': 'quiet', 'pattern': 'quiet', 'flags': 'i', 'ppm': 900}],
                        'ngramEntries': [{'normalizedTokens': ['velvet', 'shadow'],
                                          'normalizedNgram': 'velvet shadow', 'allowedPpm': 1000}]}
        report = SlopLog.create(self.service, {**REQUEST, 'generation_guards': {'prose': active},
                                               'slop_log': {'rules': supplemental}})
        report.content('velvet shadow quiet', None)
        report.guard_result({'slopSegments': ['velvet shadow quiet'], 'slopRanges': [[0, 19]], 'slopEvents': []})
        summary, _ = self.read_summary(report.finish('stop', {}))
        rows = {(row['kind'], row['key']): row for row in summary['rules']}
        self.assertEqual(rows[('word', 'velvet')]['ppm_limit'], 17)
        self.assertEqual(rows[('regex', 'quiet')]['ppm_limit'], 23)
        self.assertEqual(rows[('ngram', 'velvet shadow')]['ppm_limit'], 31)
        self.assertEqual(rows[('word', 'other')]['ppm_limit'], 4)


class ConfidenceTests(unittest.TestCase):
    def test_runs_respect_thresholds_pauses_field_boundaries_and_context(self):
        config = _confidence({"min_hits": 2, "max_span_tokens": 8, "context_chars": 1})
        tokens = [(0, 1, 1, .8, None), (1, 2, 2, 1.0, None), (2, 3, 3, .8, None),
                  (3, 4, 4, .1, None), (4, 5, 5, .8, None), (5, 6, 6, .8, None)]
        events = list(_runs(tokens, config, 'abcdef', [(0, 4), (4, 6)]))
        self.assertEqual([(e['key'], e['hits'], e['paused']) for e in events], [('abc', 2, 1), ('ef', 2, 0)])

    @unittest.skipUnless(os.getenv('ADAMANT_TEST_GUARD_WORKER'), 'requires an explicitly supplied external guard worker')
    def test_real_worker_replacement_and_allowed_matches_reach_report(self):
        class Tokenizer:
            words = {1: b'bad ', 2: b'good ', 3: b'ok ', 99: b'<stop>'}
            def token_bytes(self, token): return self.words[token]
            def encode(self, text, parse_special=False):
                return [next(key for key, value in self.words.items() if value == text.encode())]

        rules = {'proseMode': 'plain', 'wordThresholds': [['bad', 0], ['ok', 1000000]],
                 'regexDefinitions': [{'name': 'OK', 'source': 'ok', 'ppm': 1000000}]}
        with tempfile.TemporaryDirectory() as directory:
            service = SimpleNamespace(slop_log_dir=directory, model='mock', sampling_defaults={}, engine=SimpleNamespace(info={}))
            request = {'messages': [], 'generation_guards': {'prose': rules}, 'slop_log': True}
            report = SlopLog.create(service, request)
            with GuardSession(os.environ['ADAMANT_TEST_GUARD_WORKER'], Tokenizer(),
                              {'prose': rules}, {99}, 20, False, report=report) as guard:
                reply, _ = guard.step({'id': 1, 'logprob': -0.1, 'top': [(2, -0.2)]}, 19, False)
                self.assertTrue(reply.startswith('GCHANGE '), reply)
                guard.step({'id': 3, 'logprob': -0.1, 'top': []}, 18, False)
                _, approved = guard.step({'id': 99, 'logprob': -0.1, 'top': []}, 17, True)
                for sample in approved:
                    if sample['id'] != 99:
                        report.content(Tokenizer.words[sample['id']].decode(), None)
            metadata = report.finish('stop', {})
            summary = json.loads((Path(directory) / metadata['files']['summary']).read_text())
            rows = {(row['kind'], row['key']): row for row in summary['rules']}
            self.assertEqual((rows[('word', 'bad')]['replaced'], rows[('word', 'bad')]['final']), (1, 0))
            self.assertEqual(rows[('word', 'ok')]['final'], 1)
            self.assertEqual(rows[('regex', 'OK')]['final'], 1)
            self.assertEqual(rows[('word', 'ok')]['attempted'], 1)
            self.assertEqual(rows[('regex', 'OK')]['attempted'], 1)


if __name__ == "__main__":
    unittest.main()
