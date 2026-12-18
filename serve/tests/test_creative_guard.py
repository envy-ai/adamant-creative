import os
import io
import queue
import threading
import unittest
from types import SimpleNamespace

from serve.engine.errors import EngineError
from serve.engine.guards import GuardSession
from serve.engine.process import ProcessEngine


def sample(token):
    return {'id': token, 'logprob': -0.1, 'top': []}


class CreativeGuardTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv('ADAMANT_TEST_GUARD_WORKER'), 'requires an explicitly supplied guard worker')
    def test_real_token_prefix_rewinds_partial_token_and_masks_next_draw(self):
        class Tokens:
            tokens = ['>R', '>', 'Res', 'Result', 'x', '<stop>', 'Reserve']
            special_tokens = {'<stop>': 5}
            def token_bytes(self, token): return self.tokens[token].encode()
            def encode(self, text, parse_special=False): return [self.tokens.index(text)] if text else []
        guards = {'creative_decoding': {'triggers': [{'literal': '>'}],
                                        'beginnings': ['Res'], 'seed': 1}}
        with GuardSession(os.environ['ADAMANT_TEST_GUARD_WORKER'], Tokens(), guards, {5}, 20, False, banned_ids={6}) as guard:
            reply, approved = guard.step(sample(0), 19, False)
            self.assertEqual(reply, 'GMASK 2 2 3 GCHANGE 0 0 1 1')
            self.assertEqual([item['id'] for item in approved], [1])
            self.assertEqual([item['id'] for item in guard.journal], [1])
            _, emitted = guard.step(sample(3), 18, False)
            _, final = guard.step(sample(5), 17, True)
            visible = b''.join(Tokens().token_bytes(item['id']) for item in approved + emitted + final if item['id'] != 5)
            self.assertEqual(visible, b'>Result')

    @unittest.skipUnless(os.getenv('ADAMANT_TEST_GUARD_WORKER'), 'requires an explicitly supplied guard worker')
    def test_real_token_prefix_at_boundary_masks_without_rewind(self):
        class Tokens:
            tokens = [':', 'Bor', 'Boring', 'other', '<stop>']
            special_tokens = {'<stop>': 4}
            def token_bytes(self, token): return self.tokens[token].encode()
            def encode(self, text, parse_special=False): return [self.tokens.index(text)] if text else []
        guards = {'creative_decoding': {'triggers': [{'literal': ':'}],
                                        'beginnings': ['Bor'], 'seed': 1}}
        with GuardSession(os.environ['ADAMANT_TEST_GUARD_WORKER'], Tokens(), guards, {4}, 20, False) as guard:
            reply, _ = guard.step(sample(0), 19, False)
            self.assertEqual(reply, 'GMASK 2 1 2 GKEEP')

    @unittest.skipUnless(os.getenv('ADAMANT_TEST_GUARD_WORKER'), 'requires an explicitly supplied guard worker')
    def test_last_available_draw_is_masked_only_when_no_replay_is_needed(self):
        class Tokens:
            tokens = [':', ':x', 'Bor', '<stop>']
            special_tokens = {'<stop>': 3}
            def token_bytes(self, token): return self.tokens[token].encode()
            def encode(self, text, parse_special=False): return [self.tokens.index(text)] if text else []
        guards = {'creative_decoding': {'triggers': [{'literal': ':'}], 'beginnings': ['Bor'], 'seed': 1}}
        with GuardSession(os.environ['ADAMANT_TEST_GUARD_WORKER'], Tokens(), guards, {3}, 2, False) as guard:
            reply, _ = guard.step(sample(0), 1, False)
            self.assertEqual(reply, 'GMASK 1 2 GKEEP')
        with GuardSession(os.environ['ADAMANT_TEST_GUARD_WORKER'], Tokens(), guards, {3}, 2, False) as guard:
            reply, approved = guard.step(sample(1), 1, False)
            self.assertEqual(reply, 'GKEEP')
            self.assertEqual([item['id'] for item in approved], [1])

    @unittest.skipUnless(os.getenv('ADAMANT_TEST_GUARD_WORKER'), 'requires an explicitly supplied guard worker')
    def test_preflight_excludes_unavailable_and_rejects_empty_pool(self):
        class Tokens:
            tokens = [':', 'Boring', '<stop>']
            special_tokens = {'<stop>': 2}
            def token_bytes(self, token): return self.tokens[token].encode()
            def encode(self, text, parse_special=False): return [self.tokens.index(text)] if text else []
        config = {'triggers': [{'literal': ':'}],
                  'beginnings': ['Unmatchable', 'Bor'], 'seed': 1}
        with GuardSession(os.environ['ADAMANT_TEST_GUARD_WORKER'], Tokens(),
                          {'creative_decoding': config}, {2}, 20, False) as guard:
            self.assertEqual(guard.prefixes, {'Bor'})
            self.assertEqual(guard.step(sample(0), 19, False)[0], 'GMASK 1 1 GKEEP')
        config['beginnings'] = ['Unmatchable']
        with self.assertRaisesRegex(ValueError, 'prefix|beginning'):
            with GuardSession(os.environ['ADAMANT_TEST_GUARD_WORKER'], Tokens(),
                              {'creative_decoding': config}, {2}, 20, False):
                pass

    @unittest.skipUnless(os.getenv('ADAMANT_TEST_GUARD_WORKER'), 'requires an explicitly supplied guard worker')
    def test_named_verb_pool_and_per_trigger_override_are_masked(self):
        class Tokens:
            tokens = [':', ';', 'Before', 'Began', 'Zzebra', '<stop>']
            special_tokens = {'<stop>': 5}
            def token_bytes(self, token): return self.tokens[token].encode()
            def encode(self, text, parse_special=False): return [self.tokens.index(text)] if text else []
        guards = {'creative_decoding': {'triggers': [{'literal': ':'}, {'literal': ';', 'beginnings': ['Zz']}],
                                        'beginnings': 'verbs', 'seed': 1}}
        with GuardSession(os.environ['ADAMANT_TEST_GUARD_WORKER'], Tokens(), guards, {5}, 20, False) as guard:
            self.assertEqual(guard.step(sample(0), 19, False)[0], 'GMASK 2 2 3 GKEEP')
            self.assertEqual(guard.step(sample(1), 18, False)[0], 'GMASK 1 4 GKEEP')

    @unittest.skipUnless(os.getenv('ADAMANT_TEST_GUARD_WORKER'), 'requires an explicitly supplied guard worker')
    def test_native_mock_stream_never_emits_mask_protocol(self):
        class Tokens:
            tokens = ['>R', '>', 'Res', 'Result', '<stop>']
            special_tokens = {'<stop>': 4}
            def token_bytes(self, token): return self.tokens[token].encode()
            def encode(self, text, parse_special=False): return [self.tokens.index(text)] if text else []
        engine = ProcessEngine.__new__(ProcessEngine)
        engine.silence_s, engine.batch, engine.can_stop = 0, 0, False
        engine.proc = SimpleNamespace(stdin=io.StringIO())
        engine.lines = queue.Queue()
        engine._parse_done = lambda _line: None
        engine._send = lambda line: engine.proc.stdin.write(line + '\n')
        for line in ['TL 0 -0.1', 'GUARD 19 0', 'TL 3 -0.1', 'GUARD 18 0',
                     'TL 4 -0.1', 'GUARD 17 1', 'DONE']:
            engine.lines.put(line + '\n')
        guards = {'creative_decoding': {'triggers': [{'literal': '>'}],
                                        'beginnings': ['Res'], 'seed': 1}}
        with GuardSession(os.environ['ADAMANT_TEST_GUARD_WORKER'], Tokens(), guards, {4}, 20, False) as guard:
            streamed = list(engine._generate_single([1], 20, {}, threading.Event(), None, None, guard))
        self.assertEqual(b''.join(Tokens().token_bytes(item) for item in streamed if item != 4), b'>Result')
        self.assertIn('GMASK 2 2 3 GCHANGE', engine.proc.stdin.getvalue())


if __name__ == '__main__':
    unittest.main()
