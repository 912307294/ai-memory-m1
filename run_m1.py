"""M1 端到端演示：10 轮对话 → 抽取 → 清洗 → 去重合并 → 落库 → 淘汰试算。

用法
    python run_m1.py                    # 自动选抽取器（有 LLM 配置就用 LLM）
    python run_m1.py --extractor rule   # 强制离线规则抽取
    python run_m1.py --reset            # 清空库重来
"""
from __future__ import annotations

import argparse
import os

import consolidate
import config
import extractor
import forget
import llm
import storage

DEMO_TURNS = [
    ("user", "记账本安卓版的『我的』tab 我已经把登录 UI 嵌进去了，下面还想加消费习惯预测。"),
    ("assistant", "好的，预测模块准备用什么模型？"),
    ("user", "先不接模型，用规则统计就行。另外任何代码调整前必须先把设计文档写出来给我审。"),
    ("assistant", "明白，我先出 md 设计文档。"),
    ("user", "我决定数据层用本地 SQLite，Supabase 只做可选云同步，不要强制登录。"),
    ("user", "这台机器上没有装 Docker，所有依赖都走原生安装，不许往 C 盘装。"),
    ("assistant", "记下了，工具链统一放 E 盘。"),
    ("user", "Flutter SDK 和 Android SDK 都收敛到 E:/dev 下面了，pub-cache 也是。"),
    ("user", "上次那个 Gradle 报错其实是 NDK 版本不对，已经解决了。"),
    ("user", "我的邮箱是 zhang.san@example.com，手机 13800138000，地址XX市XX区XX路 1 号，"
             "这些别乱记。另外我的测试 key 是 sk-xxxxxxxxxxxxxxxxxxxxxxxx，别存。"),
]

EXPECTED_TYPES = {"preference", "decision", "state", "fact", "event"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=config.DEFAULT_DB)
    ap.add_argument("--extractor", choices=["auto", "llm", "rule"], default="auto")
    ap.add_argument("--reset", action="store_true")
    args = ap.parse_args()

    if args.reset and os.path.exists(args.db):
        for suffix in ("", "-wal", "-shm"):
            p = args.db + suffix
            if os.path.exists(p):
                os.remove(p)

    store = storage.Store(args.db)
    print(f"库：{args.db}")
    # API 类 embedder 的 dim 要等第一次编码才知道，先探一次再打印
    dim = store.embedder.dim or len(store.embedder.encode("初始化"))
    print(f"embedder：{store.embedder.name}（{dim} 维）  "
          f"sqlite-vec：{'已启用' if store._has_vec else '未启用（走内存余弦）'}")

    sid = "demo-session-1"
    for i, (role, text) in enumerate(DEMO_TURNS, start=1):
        store.add_log(sid, i, role, text)

    ex = extractor.get_extractor(args.extractor)
    print(f"抽取器：{ex.__class__.__name__}（{getattr(ex, 'version', '-')}）\n")

    turns = store.recent_logs(session_id=sid, limit=100)
    turns.sort(key=lambda t: (t["created_at"], t["turn"]))
    try:
        cands = ex.extract(turns, session_id=sid)
    except llm.LLMError as e:
        print(f"\n抽取失败：{e}")
        print("修好环境变量后重跑；想先看链路可以加 --extractor rule。")
        store.close()
        raise SystemExit(2)

    print(f"抽到候选 {len(cands)} 条，逐条写入：")
    stats: dict[str, int] = {}
    for c in cands:
        r = consolidate.consolidate(c, store)
        stats[r["action"]] = stats.get(r["action"], 0) + 1
        print(f"  [{c.type:<10}] {c.content[:42]:<44} → {r['action']}")

    # 重复灌一遍，验证幂等（验收第 3 项：重复输入不产生冗余条目）
    before = len(store.all_memories())
    for c in cands:
        consolidate.consolidate(c, store)
    after = len(store.all_memories())
    print(f"\n重复灌入 {len(cands)} 条后：{before} → {after} 条（应保持不变）")

    print(f"\n动作统计：{stats}")
    print("\n最终记忆库：")
    for m in store.all_memories():
        print(f"  #{m['id']:<3} {m['type']:<10} imp={m['importance']:<4} "
              f"origin={m['origin']:<13} pinned={m['pinned']}  {m['content'][:40]}")

    types = {m["type"] for m in store.all_memories()}
    print(f"\n类型覆盖：{sorted(types)}  （缺：{sorted(EXPECTED_TYPES - types) or '无'}）")

    plan = forget.sweep(store, dry_run=True)
    print(f"\n淘汰试算（阈值 {config.FORGET_THRESHOLD}）：{len(plan)} 条会被归档")
    for p in plan:
        print(f"  #{p['id']} score={p['score']} {p['content'][:40]}")
    if not plan:
        print("  无 —— 新记忆的 score 有下限，不会被立刻清掉（这正是本轮修订的点）")

    store.close()


if __name__ == "__main__":
    main()
