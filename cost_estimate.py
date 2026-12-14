"""成本核算（M1 第 7 项 / 设计 8.2-3）。

算的是"单用户日均 token"，用来回答一个真问题：这套东西能撑到多少用户。

口径
----
写入端
  抽取：每 N 轮触发一次，输入 = N 轮对话 + system prompt(~450 tok)，
        输出 = 实测约 200 tok（5~10 条 JSON）
  巩固：第 7 天对每条会话补抽一次，按 1 次/会话/周摊到每天
读取端
  每轮对话最多 1 次检索；非检索轮次零成本（触发层拦住）
  embedding 查询 ~20 tok
存储
  七日热窗口内全部对话都要建向量 → 每天 T 轮 × 每轮 tok 都要 embed 一次
"""
from __future__ import annotations

import argparse
import json

import config

SYSTEM_PROMPT_TOKENS = 450
EXTRACT_OUTPUT_TOKENS = 200
RETRIEVE_TOKENS = 20


def daily_tokens(turns_per_day: int, tokens_per_turn: int,
                 extract_every_n: int = config.EXTRACT_EVERY_N_TURNS,
                 recall_ratio: float = 0.35,
                 consolidate_factor: float = 0.15) -> dict:
    """返回单用户日消耗分解（token）。"""
    extract_calls = turns_per_day / max(1, extract_every_n)
    extract_in = extract_calls * (extract_every_n * tokens_per_turn + SYSTEM_PROMPT_TOKENS)
    extract_out = extract_calls * EXTRACT_OUTPUT_TOKENS

    # 第 7 天巩固补抽：1 次/会话/周，等同每天 extract_calls/7 的量
    consolidate_in = extract_in * consolidate_factor
    consolidate_out = extract_out * consolidate_factor

    # 七日窗口内全部对话建向量
    embed_tokens = turns_per_day * tokens_per_turn

    # 读取端
    retrieve_calls = turns_per_day * recall_ratio
    retrieve = retrieve_calls * (RETRIEVE_TOKENS + config.INJECT_INDEX_BUDGET_TOKENS * 0.5)

    total = extract_in + extract_out + consolidate_in + consolidate_out + embed_tokens + retrieve
    return {
        "turns_per_day": turns_per_day,
        "extract_in": round(extract_in),
        "extract_out": round(extract_out),
        "consolidate_in": round(consolidate_in),
        "consolidate_out": round(consolidate_out),
        "embed": round(embed_tokens),
        "retrieve": round(retrieve),
        "total": round(total),
    }


def scale_table(profiles=(20, 50, 100, 300), tokens_per_turn=350,
                price_per_mtok: float = 1.0) -> list[dict]:
    rows = []
    for t in profiles:
        r = daily_tokens(t, tokens_per_turn)
        rows.append({**r,
                     "monthly_tok": round(r["total"] * 30),
                     "monthly_rmb": round(r["total"] * 30 / 1_000_000 * price_per_mtok, 2)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="单用户日均 token 成本核算")
    ap.add_argument("--tokens-per-turn", type=int, default=350)
    ap.add_argument("--price", type=float, default=1.0, help="每百万 token 单价（元）")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    rows = scale_table(tokens_per_turn=args.tokens_per_turn, price_per_mtok=args.price)
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return

    hdr = ("轮/天", "抽取入", "抽取出", "巩固", "embed", "检索", "日合计", "月合计(M)", "月成本(元)")
    print("单用户日 token 消耗（每轮 %d tok，单价 %.2f 元/百万 tok）\n"
          % (args.tokens_per_turn, args.price))
    print("{:<7}{:>9}{:>8}{:>8}{:>9}{:>8}{:>10}{:>12}{:>12}".format(*hdr))
    for r in rows:
        print("{:<7}{:>9}{:>8}{:>8}{:>9}{:>8}{:>10}{:>12.2f}{:>12.2f}".format(
            r["turns_per_day"], r["extract_in"], r["extract_out"],
            r["consolidate_in"] + r["consolidate_out"], r["embed"], r["retrieve"],
            r["total"], r["monthly_tok"] / 1_000_000, r["monthly_rmb"]))

    # 结论必须由数据算出来，不能写死：50 轮/天时抽取输入 21250 > embed 17500，
    # 写死"embed 是最大头"会误导优化方向。
    r = rows[0]
    parts = {
        "抽取输入": r["extract_in"],
        "抽取输出": r["extract_out"],
        "七日巩固": r["consolidate_in"] + r["consolidate_out"],
        "向量化": r["embed"],
        "读取注入": r["retrieve"],
    }
    total = max(1, r["total"])
    ordered = sorted(parts.items(), key=lambda kv: -kv[1])

    print(f"\n以 {r['turns_per_day']} 轮/天为例，各项占比：")
    for name, v in ordered:
        print(f"  {name:<8}{v:>8}  {v / total * 100:>5.1f}%")

    top_name, _ = ordered[0]
    print(f"\n最大头是「{top_name}」。")
    if "向量化" in top_name:
        print("压成本就动它：降维、批量、只对高价值轮建索引。")
    else:
        print("压成本就动它：调大 EXTRACT_EVERY_N_TURNS、压缩 system prompt。"
              "别先去动 embedding——它不是最大头。")


if __name__ == "__main__":
    main()
