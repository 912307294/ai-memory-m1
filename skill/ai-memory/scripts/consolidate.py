"""去重与合并（M1 第 3 项 / 设计 4.2）。

流程：候选 → 同类型向量 top3 → 相似度 > 0.92 视为同一条 → 按类型规则决定覆盖/共存
      → 都不命中则新增。冲突覆盖时写 supersedes 链，旧条目保留（可溯源、可回滚）。
"""
from __future__ import annotations

import config
import embedding as emb
import type_rules
from extractor import Candidate
from storage import Memory, Store


def _vec_of(store: Store, text: str) -> list[float]:
    return store.embedder.encode(text)


def _same_entity_overlap(a: list[str], b: list[str]) -> bool:
    return bool(set(a or []) & set(b or []))


# 相似度落在 [threshold, BORDERLINE) 的"临界区"：语义接近但未必是同一件事。
# 实测反例："Flutter SDK 放在 E:/dev" vs "Android SDK 放在 E:/dev" 余弦 0.8191 ——
# 字面几乎一样，实则是两条不同的记忆。若两侧实体都抽出来了且完全不重叠，
# 就判定为不同记忆，不合并。任一侧实体为空时该保护失效，退化为纯阈值判断。
BORDERLINE = 0.90


def _borderline_but_distinct(cand: Candidate, existing: dict, sim: float) -> bool:
    if sim >= BORDERLINE:
        return False
    ex_ents = existing.get("entities") or []
    if isinstance(ex_ents, str):
        import json
        try:
            ex_ents = json.loads(ex_ents)
        except ValueError:
            ex_ents = []
    if not ex_ents or not cand.entities:
        return False
    return not _same_entity_overlap(ex_ents, cand.entities)


def consolidate(cand: Candidate, store: Store, *, threshold: float = config.VEC_DEDUP_THRESHOLD
                ) -> dict:
    """写入一条候选。返回 {'action': ..., 'id': ..., 'superseded': ...}。"""
    vec = _vec_of(store, cand.content)
    hits = store.vec_search(vec, k=config.VEC_TOPK, type_filter=cand.type)

    merged_id = None
    for mid, sim in hits:
        if sim < threshold:
            continue
        existing = store.get(mid)
        if not existing:
            continue
        if _borderline_but_distinct(cand, existing, sim):
            continue
        # 幂等闸门：内容逐字相同的重复输入，只刷新元数据，不新增条目。
        # 不设这道闸，decision 类每次重灌都会多一条 supersedes 链节点，
        # "重复输入不产生冗余条目"这条验收就永远过不了。
        if sim >= 0.98 and (existing["content"] or "").strip() == cand.content.strip():
            store.update_memory(
                mid,
                importance=max(float(existing["importance"]), float(cand.importance)),
                confidence=max(float(existing["confidence"]), float(cand.confidence)),
            )
            return {"action": "unchanged", "id": mid, "superseded": None}

        d = type_rules.resolve(existing, {
            "type": cand.type, "origin": cand.origin, "confidence": cand.confidence,
        })

        if d.action == type_rules.OVERRIDE:
            if d.keep_chain:
                # decision：旧决策留作因果链，新条目 supersedes 指向它
                new_id = store.insert_memory(Memory(
                    **cand.to_memory_kwargs(), supersedes=mid, lineage_id=_lineage(store, cand)))
                return {"action": "supersede_causal", "id": new_id, "superseded": mid}
            store.update_memory(mid, content=cand.content, detail=cand.detail or None,
                                importance=cand.importance, confidence=cand.confidence,
                                origin=cand.origin)
            merged_id = mid
            return {"action": "updated", "id": mid, "superseded": None}

        if d.action == type_rules.COEXIST:
            merged_id = mid
            return {"action": "coexist", "id": mid, "superseded": None, "note": d.note}

        # APPEND：事件类不覆盖，继续往下插新条目
        continue

    # 二次判定：向量不够像但同实体同类型，且规则要求覆盖 —— 交给类型规则兜一层
    ents = cand.entities or []
    if ents and cand.type in ("preference", "state"):
        for mid, _ in store.by_entities(ents, k=3):
            existing = store.get(mid)
            if not existing or existing["type"] != cand.type:
                continue
            import json
            ex_ents = json.loads(existing.get("entities") or "[]")
            if not _same_entity_overlap(ex_ents, ents):
                continue
            d = type_rules.resolve(existing, {
                "type": cand.type, "origin": cand.origin, "confidence": cand.confidence})
            if d.action == type_rules.OVERRIDE:
                store.update_memory(mid, content=cand.content, detail=cand.detail or None,
                                    importance=cand.importance, confidence=cand.confidence,
                                    origin=cand.origin)
                return {"action": "updated_entity", "id": mid, "superseded": None}

    new_id = store.insert_memory(Memory(**cand.to_memory_kwargs(),
                                        lineage_id=_lineage(store, cand)))
    return {"action": "inserted", "id": new_id, "superseded": None}


def _lineage(store: Store, cand: Candidate) -> str | None:
    """同一会话产生的记忆共享 lineage_id，便于毒记忆批量作废（8.4 回滚半径）。"""
    return cand.source_session
