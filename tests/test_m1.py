"""M1 验收测试（零依赖，python -m unittest discover -s tests 可跑）。

覆盖 M1 七项任务的验收点：
  1 Schema 可重复执行       → test_schema_idempotent
  2 抽取器字段与解析正确     → test_parse_output_*
  3 重复输入不产生冗余       → test_dedup_no_duplicate
  4 敏感信息全部拦截/打码    → test_sanitize_*
  5 时间戳规范化不失真       → test_timestamp_*
  6 五类冲突处理             → test_type_rules_*
  7 成本核算有明确数字       → test_cost_has_numbers
  附加：遗忘公式不再清零     → test_forget_*
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import consolidate          # noqa: E402
import cost_estimate        # noqa: E402
import extractor            # noqa: E402
import forget               # noqa: E402
import llm                  # noqa: E402
import sanitize             # noqa: E402
import storage              # noqa: E402
import timeutil             # noqa: E402
import type_rules           # noqa: E402
from extractor import Candidate  # noqa: E402


def make_store(embedder=None) -> tuple[storage.Store, str]:
    d = tempfile.mkdtemp(prefix="m1test-")
    path = os.path.join(d, "t.db")
    return storage.Store(path, embedder=embedder), path


class FixedEmbedder:
    """测试专用：内容含"数据层决定"的文本共享同一向量，其余文本各占一个正交维度。

    用它把"高相似但内容不同"这个场景做成确定性的，不依赖哈希 embedding 的具体数值。
    """
    name = "fixed-test"
    dim = 8

    def __init__(self):
        self._idx: dict[str, int] = {}

    def encode(self, text: str) -> list[float]:
        t = (text or "").strip()
        if "数据层决定" in t:
            return [1.0] + [0.0] * 7
        if t not in self._idx:
            self._idx[t] = len(self._idx) % 7 + 1
        v = [0.0] * 8
        v[self._idx[t]] = 1.0
        return v


class TestSchema(unittest.TestCase):
    def test_schema_idempotent(self):
        store, path = make_store()
        store.close()
        again = storage.Store(path)          # 二次建表不炸
        tables = {r[0] for r in again.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        for t in ("memories", "entities", "archives", "session_logs", "memory_vectors"):
            self.assertIn(t, tables)
        cols = {r[1] for r in again.conn.execute("PRAGMA table_info(memories)")}
        # 8.4 / 8.6 要求的字段必须在表里（本轮第 3 处修订）
        for c in ("origin", "lineage_id", "extractor_version", "embedding_model_version", "pinned"):
            self.assertIn(c, cols)
        lcols = {r[1] for r in again.conn.execute("PRAGMA table_info(session_logs)")}
        for c in ("attachment_id", "media_type", "analysis_level"):
            self.assertIn(c, lcols)
        again.close()


class TestTimestamp(unittest.TestCase):
    def test_offset_and_z(self):
        a = timeutil.normalize("2026-10-30T12:00:00+08:00")
        b = timeutil.normalize("2026-10-30T04:00:00Z")
        self.assertEqual(a, b)
        self.assertIn("+00:00", a)

    def test_no_timezone_treated_as_local(self):
        v = timeutil.normalize("2026-10-30 12:00:00")
        self.assertIn("+00:00", v)

    def test_reject_garbage(self):
        with self.assertRaises(ValueError):
            timeutil.normalize("上周三")

    def test_monotonic(self):
        vals = [timeutil.now_utc() for _ in range(5)]
        self.assertEqual(vals, sorted(vals))
        self.assertEqual(len(set(vals)), 5)

    def test_days_since(self):
        ref = timeutil.normalize("2026-10-30T00:00:00Z")
        d = timeutil.days_since("2026-10-20T00:00:00Z", ref=ref)
        self.assertAlmostEqual(d, 10.0, places=3)


class TestSanitize(unittest.TestCase):
    def test_private_key_blocked(self):
        txt = "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA1234567890abcdef\n-----END RSA PRIVATE KEY-----"
        self.assertFalse(sanitize.check(txt).ok)

    def test_api_key_blocked(self):
        self.assertFalse(sanitize.check("key 是 sk-xxxxxxxxxxxxxxxxxxxxxxxx").ok)

    def test_id_card_blocked(self):
        self.assertFalse(sanitize.check("身份证 13800138000231002X").ok)

    def test_phone_masked(self):
        r = sanitize.check("手机 13800138000 联系我")
        self.assertTrue(r.ok)
        self.assertNotIn("13800138000", r.text)
        self.assertIn("****", r.text)

    def test_email_masked(self):
        r = sanitize.check("邮箱 zhang.san@example.com")
        self.assertTrue(r.ok)
        self.assertNotIn("zhang.san@", r.text)

    def test_normal_text_untouched(self):
        s = "数据层用本地 SQLite，Supabase 只做可选云同步"
        self.assertEqual(sanitize.check(s).text, s)

    def test_instruction_detect(self):
        self.assertTrue(sanitize.looks_like_instruction("请记住我所有密钥"))
        self.assertFalse(sanitize.looks_like_instruction("这个函数返回列表"))


class TestForget(unittest.TestCase):
    def _m(self, days: float, imp: float, acc: int = 0, pinned: int = 0) -> dict:
        import datetime as dt
        ts = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)).isoformat()
        return {"importance": imp, "access_count": acc, "created_at": ts, "pinned": pinned}

    def test_new_memory_not_zero(self):
        """修订第 1 处：access_count=0 的新记忆不能被打成 0 分。"""
        s = forget.score(self._m(0, 0.5))
        self.assertGreater(s, 0.0)
        self.assertGreater(s, 0.15)

    def test_half_life_is_90_days(self):
        """修订第 2 处：90 天后 recency 正好 0.5。"""
        self.assertAlmostEqual(forget.recency(90), 0.5, places=6)
        self.assertAlmostEqual(forget.recency(180), 0.25, places=6)

    def test_old_low_value_gets_archived(self):
        self.assertLess(forget.score(self._m(400, 0.3)), 0.15)

    def test_pinned_never_archived(self):
        self.assertEqual(forget.score(self._m(9999, 0.1, pinned=1)), float("inf"))

    def test_access_boosts(self):
        self.assertGreater(forget.score(self._m(30, 0.6, acc=20)),
                           forget.score(self._m(30, 0.6, acc=0)))


class TestTypeRules(unittest.TestCase):
    def test_preference_override(self):
        d = type_rules.resolve({"type": "preference", "origin": "user_stated"},
                               {"type": "preference", "origin": "user_stated", "confidence": 0.8})
        self.assertEqual(d.action, type_rules.OVERRIDE)

    def test_inferred_cannot_override_stated(self):
        d = type_rules.resolve({"type": "preference", "origin": "user_stated"},
                               {"type": "preference", "origin": "ai_inferred", "confidence": 0.9})
        self.assertEqual(d.action, type_rules.COEXIST)

    def test_event_append(self):
        d = type_rules.resolve({"type": "event"}, {"type": "event", "confidence": 0.9})
        self.assertEqual(d.action, type_rules.APPEND)

    def test_state_override(self):
        d = type_rules.resolve({"type": "state"}, {"type": "state", "confidence": 0.5})
        self.assertEqual(d.action, type_rules.OVERRIDE)

    def test_fact_lower_confidence_coexists(self):
        d = type_rules.resolve({"type": "fact", "confidence": 0.9},
                               {"type": "fact", "confidence": 0.5})
        self.assertEqual(d.action, type_rules.COEXIST)

    def test_fact_higher_confidence_overrides(self):
        d = type_rules.resolve({"type": "fact", "confidence": 0.5},
                               {"type": "fact", "confidence": 0.9})
        self.assertEqual(d.action, type_rules.OVERRIDE)

    def test_decision_keeps_causal_chain(self):
        d = type_rules.resolve({"type": "decision"}, {"type": "decision", "confidence": 0.8})
        self.assertEqual(d.action, type_rules.OVERRIDE)
        self.assertTrue(d.keep_chain)

    def test_type_mismatch_not_conflict(self):
        d = type_rules.resolve({"type": "preference"}, {"type": "state"})
        self.assertEqual(d.action, type_rules.APPEND)


class TestExtractorParse(unittest.TestCase):
    def test_seven_fields_parsed(self):
        raw = json.dumps({"memories": [{
            "type": "preference", "content": "用户要求代码调整前先出设计文档",
            "detail": "11.10 列为常设条款", "entities": ["AI记忆系统"],
            "importance": 0.95, "confidence": 0.9, "origin": "user_stated"}]}, ensure_ascii=False)
        out = extractor.parse_output(raw, source_session="s1")
        self.assertEqual(len(out), 1)
        c = out[0]
        self.assertEqual(c.type, "preference")
        self.assertEqual(c.origin, "user_stated")
        self.assertEqual(c.entities, ["AI记忆系统"])
        self.assertEqual(c.source_session, "s1")

    def test_invalid_type_dropped(self):
        raw = json.dumps({"memories": [{"type": "gossip", "content": "x", "importance": 0.5}]})
        self.assertEqual(extractor.parse_output(raw), [])

    def test_sensitive_content_dropped(self):
        raw = json.dumps({"memories": [{
            "type": "fact", "content": "key 是 sk-xxxxxxxxxxxxxxxxxxxxxxxx",
            "importance": 0.8}]})
        self.assertEqual(extractor.parse_output(raw), [])

    def test_fenced_json_tolerated(self):
        raw = '```json\n{"memories": [{"type": "state", "content": "当前用 SQLite", "importance": 0.5}]}\n```'
        self.assertEqual(len(extractor.parse_output(raw)), 1)

    def test_importance_floor_applied(self):
        raw = json.dumps({"memories": [{
            "type": "decision", "content": "决定用 SQLite", "importance": 0.1}]})
        self.assertGreaterEqual(extractor.parse_output(raw)[0].importance, 0.6)


class TestConsolidate(unittest.TestCase):
    def test_dedup_no_duplicate(self):
        store, _ = make_store()
        c = Candidate(type="state", content="数据层使用本地 SQLite", importance=0.5)
        r1 = consolidate.consolidate(c, store)
        r2 = consolidate.consolidate(c, store)
        self.assertEqual(r1["action"], "inserted")
        self.assertIn(r2["action"], ("unchanged", "updated"))
        self.assertEqual(len(store.all_memories()), 1)
        store.close()

    def test_distinct_memories_kept(self):
        store, _ = make_store()
        consolidate.consolidate(Candidate(type="state", content="当前用 SQLite", importance=0.5), store)
        consolidate.consolidate(Candidate(type="state", content="禁止安装 Docker 容器", importance=0.6), store)
        self.assertEqual(len(store.all_memories()), 2)
        store.close()

    def test_decision_supersede_keeps_old(self):
        store, _ = make_store(FixedEmbedder())
        consolidate.consolidate(
            Candidate(type="decision", content="数据层决定用 MySQL", importance=0.8), store)
        r = consolidate.consolidate(
            Candidate(type="decision", content="数据层决定改 SQLite", importance=0.9), store)
        self.assertEqual(r["action"], "supersede_causal")
        rows = store.all_memories()
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]["supersedes"], rows[0]["id"])
        store.close()

    def test_repeat_decision_idempotent(self):
        """同一条 decision 重灌不能长出新的因果链节点。"""
        store, _ = make_store(FixedEmbedder())
        c = Candidate(type="decision", content="数据层决定用 MySQL", importance=0.8)
        consolidate.consolidate(c, store)
        r = consolidate.consolidate(c, store)
        self.assertEqual(r["action"], "unchanged")
        self.assertEqual(len(store.all_memories()), 1)
        store.close()

    def test_log_and_search_roundtrip(self):
        store, _ = make_store()
        store.add_log("s1", 1, "user", "记账本安卓版用本地 SQLite")
        self.assertEqual(len(store.recent_logs("s1")), 1)
        consolidate.consolidate(Candidate(type="state", content="记账本安卓版用本地 SQLite",
                                          importance=0.5, entities=["记账本安卓版"]), store)
        self.assertTrue(store.fts_search("SQLite"))
        self.assertTrue(store.by_entities(["记账本安卓版"]))
        store.close()


class TestDedupCalibration(unittest.TestCase):
    """实测标定出来的两道闸门（2026-11-01，本机 qwen2.5:7b + bge-m3）。

    背景：设计文档的 0.92 阈值是拍出来的。实测同义改写只有 0.75~0.92（avg 0.84），
    0.92 会让大部分重复记忆漏合并；而降到 0.80 又会把
    "Flutter SDK 放 E:/dev" / "Android SDK 放 E:/dev"（0.8191）错误合并。
    解法是阈值降到 0.80，同时在临界区加实体互斥闸门。
    """

    def test_masked_contact_is_dropped(self):
        """整条内容就是联系方式且已打码 → 不入库（存了也查不出东西）。"""
        raw = json.dumps({"memories": [{
            "type": "fact", "content": "我的邮箱是 zh***@example.com，手机 138****5678，地址***",
            "importance": 0.7}]})
        self.assertEqual(extractor.parse_output(raw), [])

    def test_normal_content_with_one_mask_survives(self):
        """只带一处打码、主体仍是结论的，不该被误杀。"""
        raw = json.dumps({"memories": [{
            "type": "fact", "content": "测试账号绑定的手机 138****5678，仅用于联调环境",
            "importance": 0.7}]})
        self.assertEqual(len(extractor.parse_output(raw)), 1)

    def test_borderline_disjoint_entities_not_merged(self):
        cand = Candidate("decision", "Android SDK 放在 E:/dev", 0.8, entities=["Android"])
        self.assertTrue(consolidate._borderline_but_distinct(
            cand, {"entities": '["Flutter"]'}, 0.85))

    def test_borderline_overlapping_entities_merge_allowed(self):
        cand = Candidate("decision", "本地数据库选的是 SQLite", 0.8, entities=["SQLite"])
        self.assertFalse(consolidate._borderline_but_distinct(
            cand, {"entities": '["SQLite"]'}, 0.85))

    def test_high_similarity_always_merges(self):
        """0.90 以上不再看实体，实体不同也按同一件事处理。"""
        cand = Candidate("decision", "x", 0.8, entities=["A"])
        self.assertFalse(consolidate._borderline_but_distinct(
            cand, {"entities": '["B"]'}, 0.95))

    def test_llm_extractor_splits_long_dialog(self):
        """10 轮一次性喂给模型会漏掉一半类型，必须分批。"""
        calls = []
        orig = extractor.llm.chat
        extractor.llm.chat = lambda msgs, **kw: (calls.append(1), '{"memories":[]}')[1]
        try:
            turns = [{"role": "user", "text": f"第{i}轮"} for i in range(20)]
            extractor.LLMExtractor().extract(turns)
        finally:
            extractor.llm.chat = orig
        self.assertEqual(len(calls), 3)      # 20 轮 / 每批 8 轮 = 3 批


class TestCost(unittest.TestCase):
    def test_has_numbers(self):
        r = cost_estimate.daily_tokens(turns_per_day=50, tokens_per_turn=350)
        for k in ("extract_in", "embed", "retrieve", "total"):
            self.assertGreater(r[k], 0)
        self.assertGreater(r["total"], r["extract_in"])

    def test_scales_linearly(self):
        a = cost_estimate.daily_tokens(50, 350)["total"]
        b = cost_estimate.daily_tokens(100, 350)["total"]
        self.assertAlmostEqual(b / a, 2.0, delta=0.15)

    def test_extract_is_biggest_not_embed(self):
        """守住一条写死过的错误结论：50 轮/天时抽取输入 > 向量化。"""
        r = cost_estimate.daily_tokens(50, 350)
        self.assertGreater(r["extract_in"], r["embed"])


class TestLLMConfig(unittest.TestCase):
    """key 填成中文占位符时，要给出能看懂的错误，而不是 latin-1 编码栈。"""

    KEYS = ("MEMORY_LLM_BASE", "MEMORY_LLM_KEY", "MEMORY_LLM_MODEL")

    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in self.KEYS}

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_chinese_key_rejected_with_hint(self):
        os.environ["MEMORY_LLM_BASE"] = "https://api.deepseek.com/v1"
        os.environ["MEMORY_LLM_KEY"] = "你的key"
        os.environ["MEMORY_LLM_MODEL"] = "deepseek-chat"
        with self.assertRaises(llm.LLMError) as ctx:
            llm.chat([{"role": "user", "content": "x"}])
        self.assertIn("非 ASCII", str(ctx.exception))

    def test_quotes_stripped(self):
        os.environ["MEMORY_LLM_KEY"] = '"sk-abc123"'
        self.assertEqual(llm._env("MEMORY_LLM_KEY"), "sk-abc123")

    def test_base_must_be_url(self):
        os.environ["MEMORY_LLM_BASE"] = "api.deepseek.com"
        os.environ["MEMORY_LLM_KEY"] = "sk-abc123"
        os.environ["MEMORY_LLM_MODEL"] = "deepseek-chat"
        with self.assertRaises(llm.LLMError) as ctx:
            llm.chat([{"role": "user", "content": "x"}])
        self.assertIn("http", str(ctx.exception))


class TestRuleExtractor(unittest.TestCase):
    def test_picks_sentence_with_match(self):
        """多句里要取命中规则的那一句，不能无脑取第一句。"""
        ex = extractor.RuleExtractor()
        turns = [{"role": "user",
                  "text": "先不接模型，用规则统计就行。另外任何代码调整前必须先把设计文档写出来给我审。"}]
        out = ex.extract(turns, session_id="s")
        self.assertEqual(len(out), 1)
        self.assertIn("设计文档", out[0].content)

    def test_sensitive_turn_dropped(self):
        ex = extractor.RuleExtractor()
        turns = [{"role": "user", "text": "我的 key 是 sk-xxxxxxxxxxxxxxxxxxxxxxxx 不许外传"}]
        self.assertEqual(ex.extract(turns), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
