import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from serve.api.tandem import Editor, _protected, _valid_utf8


class Tokens:
    special_tokens = {'<|im_end|>': 1000}

    def encode(self, text):
        if text == '✓':
            return [900]
        return list(text.encode())

    def token_bytes(self, token):
        return b'\xe2\x9c\x93' if token == 900 else bytes([token])


class TandemEditorTests(unittest.TestCase):
    def editor(self, chunk=False):
        svc = SimpleNamespace(tok=Tokens(), engine=SimpleNamespace(eos_ids=lambda: {1001}),
                              encode_prompt=lambda *args: [42, 1000, 43])
        return Editor(svc, [{'role': 'user', 'content': 'Write a story'}], {}, chunk, False)

    def test_approval_and_replacement(self):
        editor = self.editor()
        pair = SimpleNamespace(step=Mock(side_effect=[900, ord('b')]))
        self.assertEqual(editor.review(pair, [ord('a')], 0, b'').kind, 'approvals')
        verdict = editor.review(pair, [ord('a')], 1, b'word ')
        self.assertEqual((verdict.kind, verdict.token), ('overrides', ord('b')))

    def test_lookahead_index_and_replacement(self):
        editor = self.editor(True)
        pair = SimpleNamespace(step=Mock(side_effect=[ord('2'), ord('z')]))
        verdict = editor.review(pair, [ord('a'), ord('b')], 0, b'word ')
        self.assertEqual((verdict.kind, verdict.index, verdict.token), ('overrides', 1, ord('z')))
        self.assertEqual(pair.step.call_args_list[1].args[2], 0)

    def test_invalid_verdicts(self):
        editor = self.editor(True)
        pair = SimpleNamespace(step=Mock(return_value=ord('8')))
        self.assertEqual(editor.review(pair, [ord('a')], 0, b'').kind, 'invalids')
        editor = self.editor()
        pair = SimpleNamespace(step=Mock(return_value=1001))
        self.assertEqual(editor.review(pair, [ord('a')], 0, b'').kind, 'invalids')

    def test_formatting_and_utf8_protection(self):
        self.assertTrue(_protected(b'', b'1', b'2', []))
        self.assertTrue(_protected(b'<tag', b'>', b'x', []))
        self.assertTrue(_protected(b'hello ', b'world', b'other', [b'hello world']))
        self.assertFalse(_valid_utf8(b'a', b'\xff'))
        self.assertFalse(_protected(b'ordinary ', b'word', b'term', []))

    def test_tag_and_literal_boundaries(self):
        self.assertFalse(_protected(b'<concept', b'> At', b'> By', []))
        self.assertTrue(_protected(b'<concept', b'> At', b' By', []))
        self.assertTrue(_protected(b'<concept>', b' At', b' By', [b'At dawn']))
        self.assertTrue(_protected(b'<concept> At', b' dawn', b' dusk', [b'At dawn']))
        self.assertTrue(_protected(b'<concept>', b'1', b'2', []))
        self.assertFalse(_protected(b'<concept> Once ', b'upon', b'again', []))

    def test_editor_proposal_does_not_leak_into_pending(self):
        editor = self.editor(True)
        pair = SimpleNamespace(step=Mock(side_effect=[ord('1'), ord('z'), 900]))
        verdict = editor.review(pair, [ord('a'), ord('b')], 0, b'word ')
        self.assertEqual(verdict.token, ord('z'))
        editor.pending = [verdict.token]
        editor.review(pair, [ord('c')], 1, b'word z')
        self.assertEqual(pair.step.call_args_list[2].args[2], 1)
        self.assertEqual(pair.step.call_args_list[2].args[3][0], ord('z'))

    def test_writer_reserves_eight_extra_tokens(self):
        from threading import Event
        from serve.api.tandem import generate

        engine = SimpleNamespace(info={'tandem': 1}, batch=2, max_context=18,
                                 eos_ids=lambda: {1001}, tandem=Mock())
        svc = SimpleNamespace(tok=Tokens(), engine=engine, model='mock',
                              encode_prompt=lambda *args: [42, 1000, 43])
        with self.assertRaisesRegex(ValueError, 'must fit'):
            generate(svc, {'messages': [{'role': 'user', 'content': 'Write'}],
                           'max_tokens': 8, 'tandem': {'mode': 'off'}}, Event())
        engine.tandem.assert_not_called()

    def test_generate_lookahead_veto_rolls_back_writer(self):
        from contextlib import contextmanager
        from threading import Event
        from serve.api.tandem import generate

        tok = Tokens()
        tok.decode = lambda ids: bytes(ids).decode()
        pair = SimpleNamespace(admit=Mock(), save=Mock(), restore=Mock(),
                               step=Mock(side_effect=[97, 98, 99, 1001, 50, 122, 0, 1001]))

        @contextmanager
        def tandem(cancel):
            yield pair

        engine = SimpleNamespace(info={'tandem': 1}, batch=2, max_context=65536,
                                 eos_ids=lambda: {1001}, tandem=tandem)
        svc = SimpleNamespace(tok=tok, engine=engine, model='mock',
                              encode_prompt=lambda *args: [42, 1000, 43])
        result = generate(svc, {'model': 'mock', 'messages': [{'role': 'user', 'content': 'Write'}],
                                'max_tokens': 8, 'tandem': {'mode': 'lookahead', 'trace': True}}, Event())
        self.assertEqual(result['choices'][0]['message']['content'], 'az')
        self.assertEqual(result['tandem']['rollbacks'], 1)
        self.assertEqual(result['tandem']['discarded_tokens'], 1)
        pair.restore.assert_called_once_with(0)

    def test_cancelled_request_does_not_admit_slots(self):
        from threading import Event
        from serve.api.tandem import generate
        from serve.engine.errors import ClientGone

        engine = SimpleNamespace(info={'tandem': 1}, batch=2, max_context=65536,
                                 eos_ids=lambda: {1001}, tandem=Mock())
        svc = SimpleNamespace(tok=Tokens(), engine=engine, model='mock',
                              encode_prompt=lambda *args: [42, 1000, 43])
        cancel = Event()
        cancel.set()
        with self.assertRaises(ClientGone):
            generate(svc, {'messages': [{'role': 'user', 'content': 'Write'}],
                           'max_tokens': 8, 'tandem': {'mode': 'token'}}, cancel)
        engine.tandem.assert_not_called()
