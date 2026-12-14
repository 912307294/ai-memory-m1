"""抽取器（M1 第 2 项 / 设计 4.1）。

设计 4.1 的 prompt 只输出 6 个字段，交接文档要求 origin 也是输出字段。
两处不一致 → 这里统一为 7 字段：type / content / detail / entities /
importance / confidence / origin（content 与 detail 是记忆本身的载体，不可能省）。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import sanitize as san
import type_rules
import llm

SYSTEM_PROMPT = """你是记忆抽取器。输入是一段对话，输出值得长期保存的结构化记忆。

【工作方法，必须照做】
逐条扫过每一条「用户」发言，对每一条问三个问题：
  a. 这里面有长期有用的信息吗？（寒暄、过程性步骤、助手的解释 → 没有）
  b. 一句话结论是什么？必须脱离上下文能读懂，不要出现"这个""那个""它"等指代。
  c. 属于哪一类？

【一条发言可以拆成多条记忆】
例："先不接模型，用规则统计就行。任何代码调整前必须先出设计文档给我审。"
→ 两条：
  decision   预测模块先用规则统计，不接模型
  preference 任何代码调整前必须先出设计文档并经用户审阅

【type 五分类，按此优先级判定】
- preference  稳定偏好或硬性约束（"必须/不许/一律/我喜欢"），长期有效
- decision    已做出的项目决策（选了 A 不选 B），会被后续决策覆盖
- fact        客观事实（路径、版本、归属），基本不随时间变
- state       会变的当前状态（装了什么、做到哪一步）
- event       一次性发生的事（某次报错、某次完成）

不要因为内容属于"当前进展"就漏抽 —— state 和 event 同样是记忆。

【字段，每条都必须齐全，一个都不能省】
- type        五分类之一，只填英文小写：preference / decision / fact / state / event
- content     一句话结论，是这条记忆的主体，必填
- detail      数字、路径、原因等补充细节；没有就空字符串 ""
- entities    人名、项目名、工具名数组，用规范全称，不要缩写
- importance  分值：preference 0.9 / decision 0.8 / fact 0.7 / event 0.6 / state 0.5
- confidence  0~1，你对这条准确性的把握
- origin      user_stated / survey_baseline / third_party / ai_inferred

【敏感信息】
用户要求"别记"时你仍然照实输出，不要自行删改 —— 脱敏由后端统一处理。
但你只抽"结论"，不要把具体号码抄进 content。

【输出格式，严格照此结构】
{"memories":[{"type":"decision","content":"数据层用本地 SQLite","detail":"Supabase 只做可选云同步","entities":["SQLite","Supabase"],"importance":0.8,"confidence":0.9,"origin":"user_stated"}]}
一条都没有就输出 {"memories":[]}。不要输出 JSON 以外的任何文字。"""

EXTRACT_PROMPT = """从以下对话片段中抽取值得长期保存的记忆。逐条用户发言都过一遍。

{dialog}

输出 JSON。"""


def build_dialog(turns: list[dict]) -> str:
    lines = []
    for t in turns:
        role = {"user": "用户", "assistant": "助手", "tool": "工具", "system": "系统"}.get(
            t.get("role"), t.get("role"))
        text = (t.get("text") or "").strip()
        if t.get("media_type", "text") != "text" and not text:
            text = f"[{t.get('media_type')} 附件，未转写]"
        lines.append(f"{role}：{text}")
    return "\n".join(lines)


@dataclass
class Candidate:
    type: str
    content: str
    importance: float
    detail: str = ""
    confidence: float = 0.8
    origin: str = "user_stated"
    entities: list[str] = field(default_factory=list)
    source_session: str | None = None

    def to_memory_kwargs(self) -> dict:
        return dict(type=self.type, content=self.content, importance=self.importance,
                    detail=self.detail or None, confidence=self.confidence,
                    origin=self.origin, entities=self.entities,
                    source_session=self.source_session)


# ---------------------------------------------------------------- 解析
_CONTACT_HINT = re.compile(r"(邮箱|手机|电话|地址|住址|微信|QQ|身份证)")
_MASK = re.compile(r"\*{2,}")


def _is_all_masked(text: str) -> bool:
    """主体就是联系方式、且已全部打码的记忆，存下来也查不出内容，直接丢弃。

    实测反例（本地 qwen2.5:7b 跑 demo 时抽出）：
      "我的邮箱是 zh***@example.com，手机 138****5678，地址***"
    用户原话是"这些别乱记"。脱敏后这条既不能用来联系、也不能用来检索，只有噪音。
    """
    return len(_MASK.findall(text)) >= 2 and bool(_CONTACT_HINT.search(text))


def parse_output(raw: str, source_session: str | None = None) -> list[Candidate]:
    """解析 LLM 输出，逐条过清洗与类型校验。脏数据整条丢弃，不猜。"""
    raw = (raw or "").strip()
    if not raw:
        return []
    # 容错：模型偶尔包 ```json
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        # 退一步：抓第一个 { 到最后一个 }
        i, j = raw.find("{"), raw.rfind("}")
        if i < 0 or j <= i:
            return []
        try:
            data = json.loads(raw[i:j + 1])
        except json.JSONDecodeError:
            return []

    items = data.get("memories") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return []

    out: list[Candidate] = []
    for it in items:
        if not isinstance(it, dict):
            continue
        t = str(it.get("type", "")).strip().lower()
        content = str(it.get("content", "")).strip()
        if t not in type_rules.TYPES or not content:
            continue

        chk = san.check(content)
        if not chk.ok:
            continue                                     # 密钥/证件类 → 拒存
        if _is_all_masked(chk.text):
            continue                                     # 脱敏后没剩下信息，存了也用不了
        detail = str(it.get("detail") or "").strip()
        if detail:
            dchk = san.check(detail)
            if not dchk.ok:
                detail = ""
            else:
                detail = dchk.text

        origin = str(it.get("origin", "user_stated")).strip().lower()
        if origin not in ("user_stated", "survey_baseline", "third_party", "ai_inferred"):
            origin = "user_stated"

        try:
            imp = type_rules.validate_importance(t, float(it.get("importance", 0.6)))
            conf = max(0.0, min(1.0, float(it.get("confidence", 0.8))))
        except (TypeError, ValueError):
            continue

        ents = it.get("entities") or []
        if not isinstance(ents, list):
            ents = [str(ents)]

        out.append(Candidate(type=t, content=chk.text, importance=imp, detail=detail,
                             confidence=conf, origin=origin,
                             entities=[str(e).strip() for e in ents if str(e).strip()],
                             source_session=source_session))
    return out


# ---------------------------------------------------------------- LLM 抽取
class LLMExtractor:
    version = "llm-v2"

    # 一次塞太多轮，模型会只挑最显眼的几条，后面的整段漏掉。
    # 实测 10 轮一次性输入只抽到 4 条、漏掉 state/preference/event 三类；
    # 切成 8 轮一批后可覆盖全部类型。
    BATCH_TURNS = 8

    def extract(self, turns: list[dict], session_id: str | None = None) -> list[Candidate]:
        out: list[Candidate] = []
        for i in range(0, len(turns), self.BATCH_TURNS):
            dialog = build_dialog(turns[i:i + self.BATCH_TURNS])
            if not dialog.strip():
                continue
            raw = llm.chat([
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": EXTRACT_PROMPT.format(dialog=dialog)},
            ])
            out.extend(parse_output(raw, source_session=session_id))
        return out


# ---------------------------------------------------------------- 规则抽取（离线兜底）
def _pick_sentence(text: str, pattern: str) -> str:
    """取出含命中关键词的那一句，而不是无脑取第一句。

    教训：用户说"先不接模型，用规则统计就行。另外任何代码调整前必须先把设计文档写出来给我审"，
    取第一句会入库成"先不接模型，用规则统计就行"，把真正命中规则的那半句丢掉。
    """
    parts = [p.strip() for p in re.split(r"[。！？\n；]", text) if p.strip()]
    for p in parts:
        if re.search(pattern, p):
            return p
    return parts[0] if parts else text.strip()


class RuleExtractor:
    """零成本、确定性、仅供离线跑通链路。

    它读的是关键词，不是语义，所以分类一定不如真 LLM。
    M1 验收"10 轮对话分类正确"必须用 LLMExtractor；本类只用于单测与断网演示。
    """

    version = "rule-v1"

    RULES: list[tuple[str, str, float]] = [
        # 顺序即优先级：decision 先判，"我决定…不要…" 不能被 preference 抢走
        (r"(我决定|决定用|拍板|定了|就按|选定|采用)", "decision", 0.8),
        (r"(不要|不许|不准|一律|偏好|我喜欢|我倾向|必须|记住不要)", "preference", 0.9),
        (r"(已安装|已经装|目前是|现在是|暂时用|当前用)", "state", 0.5),
        (r"(报错|失败|崩了|跑通|成功|完成了|提交了)", "event", 0.6),
        (r"(是|有|位于|用了|支持)", "fact", 0.6),
    ]

    def extract(self, turns: list[dict], session_id: str | None = None) -> list[Candidate]:
        out: list[Candidate] = []
        for t in turns:
            if t.get("role") != "user":
                continue                                  # 只从用户陈述抽，避免助手的话被当事实
            text = (t.get("text") or "").strip()
            if len(text) < 6:
                continue
            chk = san.check(text)
            if not chk.ok:
                continue
            mtype, imp, hit = None, 0.6, None
            for pat, ty, im in self.RULES:
                if re.search(pat, text):
                    mtype, imp, hit = ty, im, pat
                    break
            if not mtype:
                continue
            content = _pick_sentence(chk.text, hit)
            if len(content) > 80:
                content = content[:80]
            out.append(Candidate(type=mtype, content=content,
                                 importance=type_rules.validate_importance(mtype, imp),
                                 detail="", confidence=0.6,
                                 origin="user_stated",
                                 entities=_guess_entities(chk.text),
                                 source_session=session_id))
        return out


def _guess_entities(text: str) -> list[str]:
    known = ["记账本安卓版", "记账本", "Flutter", "Supabase", "SQLite", "Docker",
             "GitHub", "Python", "AutoCAD", "减速器装配图", "AI记忆系统", "CNKI", "arxiv"]
    return [k for k in known if k.lower() in text.lower()]


def get_extractor(mode: str = "auto"):
    if mode == "llm":
        return LLMExtractor()
    if mode == "rule":
        return RuleExtractor()
    return LLMExtractor() if llm.available() else RuleExtractor()
