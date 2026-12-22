"""serve/test_reply_tokens.py - #360: the next prompt keeps the token ids the model wrote, when the text is the same.

    python -m unittest serve.test_reply_tokens -v
"""
from __future__ import annotations

import json
import sys
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.reply_tokens import ReplyTokens  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402
from serve.test_server import CTX  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAIR = 5000                                          # one id for the two bytes "ab": a split encode() never gives


class PairTokenizer(ByteTokenizer):
    special_tokens = {s: 256 + k for k, s in enumerate(ByteTokenizer.SPECIALS)}

    def token_bytes(self, i):
        return self.decode([i]).encode() if i >= 256 else bytes([i])

    def decode(self, ids):
        return super().decode([x for i in ids for x in ((97, 98) if i == PAIR else (i,))])


class Tok:
    """ids below 256 are bytes, 300+ are pieces, 900+ are control tokens that read like text."""
    pieces = {300: b"ab", 301: b"cd", 302: b"bc", 303: b"abcd", 304: "ก".encode()[:2], 305: "ก".encode()[2:],
              306: "ก".encode()}
    special_tokens = {"<e>": 900, "<s>": 901}

    def token_bytes(self, i):
        return {900: b"<e>", 901: b"<s>"}.get(i) or self.pieces.get(i) or bytes([i])


class Respell(unittest.TestCase):
    def check(self, prompt, reply, new, want):
        r = ReplyTokens(Tok())
        r.remember(prompt, reply)
        got = r.respell(new)
        self.assertEqual(got, want)
        text = Tok().token_bytes
        self.assertEqual(b"".join(map(text, got)), b"".join(map(text, new)))

    def test_the_same_text_gets_the_ids_the_model_wrote(self):
        self.check([901, 1], [300, 301, 900], [901, 1, 303, 900, 901, 7], [901, 1, 300, 301, 900, 901, 7])
        self.check([901, 1], [97, 302, 100, 900], [901, 1, 303, 900, 7], [901, 1, 97, 302, 100, 900, 7])

    def test_a_character_split_across_tokens(self):
        self.check([901], [304, 305, 900], [901, 306, 900, 7], [901, 304, 305, 900, 7])

    def test_a_reply_cut_inside_a_token_keeps_what_fits(self):
        self.check([901], [300, 99], [901, 300, 301, 900], [901, 300, 301, 900])

    def test_changed_text_uses_the_old_ids_up_to_the_change(self):
        self.check([901], [97, 98, 5, 97, 98, 900], [901, 300, 5, 300, 6, 300, 900], [901, 97, 98, 5, 97, 98, 6, 300, 900])

    def test_a_control_token_is_not_its_text(self):
        self.check([901], [97, 98, 900, 8], [901, 300, 60, 101, 62, 8], [901, 97, 98, 60, 101, 62, 8])
        self.check([901], [97, 98, 60, 101, 62, 8], [901, 300, 900, 8], [901, 97, 98, 900, 8])

    def test_every_earlier_reply_keeps_its_ids(self):
        r = ReplyTokens(Tok())
        r.remember([901, 1], [97, 98, 900])
        second = r.respell([901, 1, 300, 900, 2])
        r.remember(second, [99, 100, 900])
        self.assertEqual(r.respell([901, 1, 300, 900, 2, 301, 900, 3]), [901, 1, 97, 98, 900, 2, 99, 100, 900, 3])

    def test_the_conversation_that_matches_longest_is_used(self):
        r = ReplyTokens(Tok())
        r.remember([901, 1], [97, 98, 900])
        r.remember([901, 2], [99, 100, 900])
        self.assertEqual(r.respell([901, 1, 300, 900, 3]), [901, 1, 97, 98, 900, 3])
        self.assertEqual(r.respell([901, 2, 301, 900, 3]), [901, 2, 99, 100, 900, 3])
        self.assertEqual(r.respell([7, 300]), [7, 300])

    def test_short_requests_do_not_push_a_waiting_conversation_out(self):
        r = ReplyTokens(Tok())
        r.remember([901, 1], [97, 98, 900])
        for k in range(100):
            r.remember([901, 2, k], [5, 900])
        self.assertEqual(r.respell([901, 1, 300, 900, 3]), [901, 1, 97, 98, 900, 3])

    def test_the_memory_is_bounded(self):
        r = ReplyTokens(Tok(), tokens=1000)
        for k in range(20):
            r.remember([901, k] + [7] * 98, [900])
        self.assertLessEqual(sum(map(len, r.kept)), 1000)
        r.remember([1] * 2000, [900])                    # longer than the whole budget: the latest is still kept
        self.assertEqual(len(r.kept), 1)

    def test_an_id_outside_the_vocabulary_only_ends_the_match(self):
        self.check([901], [97, 98, 99999], [901, 300, 5], [901, 97, 98, 5])


class OverHttp(unittest.TestCase):
    def test_the_next_turn_starts_with_the_ids_of_the_last_reply(self):
        tok = PairTokenizer()
        end = tok.encode("<|im_end|>", parse_special=True)
        seen = []

        class Engine(MockEngine):
            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                seen.append(list(ids))
                yield from tok.encode("ok\n</think>\n\n", parse_special=True) + [PAIR, 33] + end

        svc = Service(Engine(tok, "", max_context=CTX), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        httpd = serve(svc, port=0)
        try:
            def ask(messages):
                req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_address[1]}/v1/chat/completions",
                                             data=json.dumps({"messages": messages, "max_tokens": 50}).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    return json.loads(r.read())["choices"][0]["message"]
            chat = [{"role": "user", "content": "hi"}]
            m = ask(chat)
            self.assertEqual(m["content"], "ab!")
            ask(chat + [{"role": "assistant", "content": m["content"], "reasoning_content": m["reasoning_content"]},
                        {"role": "user", "content": "more"}])
        finally:
            httpd.shutdown()
            httpd.server_close()
        self.assertIn(PAIR, seen[1])
        self.assertEqual(tok.decode(seen[1]).count("ab!"), 1)

    def test_a_prompt_that_only_fits_in_plain_ids_keeps_them(self):
        tok = PairTokenizer()
        svc = Service(MockEngine(tok, "", max_context=CTX), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        chat = [{"role": "user", "content": "hi"}]
        ids = svc.prepare(chat, None, {}, 10, 1)[0]
        svc.reply_tokens.respell = lambda x: x + [32] * CTX
        self.assertEqual(svc.prepare(chat, None, {}, 10, 1)[0], ids)

    def test_a_marked_prefix_with_a_reply_in_it_keeps_its_length(self):
        tok = PairTokenizer()
        svc = Service(MockEngine(tok, "", max_context=CTX), tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        chat = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ab ab"},
                {"role": "user", "content": "more"}]
        ids = svc.prepare(chat, None, {}, 10, 1)[0]
        want = svc.resolve_prefix({"messages": 2}, chat, None, {}, ids)["tokens"]
        at = next(i for i in range(len(ids)) if tok.decode(ids[i:i + 5]) == "ab ab")
        svc.reply_tokens.remember(ids[:at], [PAIR, 32, PAIR] + ids[at + 5:at + 6])
        again = svc.prepare(chat, None, {}, 10, 1)[0]
        self.assertEqual(len(again), len(ids) - 2)
        self.assertEqual(svc.resolve_prefix({"messages": 2}, chat, None, {}, again)["tokens"], want - 2)


if __name__ == "__main__":
    unittest.main()
