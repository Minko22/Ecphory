from __future__ import annotations

import asyncio
import json
import math
import re
import time
from collections import Counter
from typing import Any, Literal

from pydantic import BaseModel, Field

from christmas_eve.memory_config import DEFAULT_MEMORY_CONFIG, MemoryCategory, MemoryPolicyConfig
from christmas_eve.ollama import MOCK_MODEL_ID, MockModel, Ollama
from christmas_eve.storage import (
    CandidateOp,
    MemoryRecord,
    MemoryCapacityError,
    Storage,
)

AutoMemoryMode = Literal["auto", "confirm", "manual"]

# Stopwords & trivial replies that should never trigger LLM extraction overhead.
_TRIVIAL_REPLIES = {
    "你好", "您好", "嗨", "hi", "hello", "谢谢", "感谢", "好的", "好", "嗯", "行",
    "明白", "收到", "继续", "ok", "okay", "可以", "没问题", "赞", "不错", "谢谢你", "辛苦了",
}

_EPHEMERAL_ONLY_RE = re.compile(
    r"(今天这一次|仅这一次|这一次请|这次临时|只这一次|这一轮|仅本轮|just this once|for this turn only)",
    re.IGNORECASE,
)

# Explicit cues indicating the user may be sharing long-term personal info, preferences, projects, or memory commands.
_PERSONAL_SIGNAL_RE = re.compile(
    r"(记住|记一下|别忘|忘掉|忘记|不要再记|删除关于|更新.*记忆|"
    r"以后|今后|每次|一直|总是|默认|长期|"
    r"我是|我叫|我在|我的|我用|我平时|我习惯|我喜欢|我不喜欢|我讨厌|我偏好|我希望|我需要|我想要|"
    r"别用|不要用|少用|尽量|先给结论|大白话|通俗|简洁|详细|风格|称呼|"
    r"我姓|我住|我爱吃|正在做|正在开发|准备考|计划学|项目|过敏|忌口|家里|养了一只|住在|专业是|工作是|"
    r"remember|forget|my name|i am\b|i'm\b|i prefer|i like|i hate|from now on|always |working on)",
    re.IGNORECASE,
)

_TOOL_ONLY_HINT_RE = re.compile(
    r"^(?:请帮我|帮我)?(?:整理工作区|查看工作区|列出文件|读取文件|搜索文件|现在几点|今天几号|当前时间|计算[:：\s])"
)

# Pairs of opposing preference poles used to catch contradictions even when the LLM returns "add".
_CONFLICT_POLES: list[tuple[tuple[str, ...], tuple[str, ...]]] = [
    (("简洁", "简短", "精简", "少废话", "直接给结论", "简明", "不要太详细", "别太详细", "别太长", "不要写太长"), ("详细", "展开", "详尽", "长篇", "深入细讲")),
    (("用中文", "中文回答", "用汉语"), ("用英文", "英文回答", "用英语", "english")),
    (("大白话", "通俗", "别用术语", "不用术语", "避免专业术语", "少用术语", "小白"), ("专业术语", "学术风格", "硬核技术")),
    (("先给结论", "结论优先", "先说重点"), ("先讲背景", "循序渐进", "先铺垫")),
    (("表格", "列表", "分点"), ("纯段落", "不要列表", "不要表格", "散文")),
]

_NEGATION_PREFIX_RE = re.compile(r"(?:避免|不要|不用|别用|少用|不要太|别太|不要写太|不想要|切忌|禁止)")

_GLOBAL_SCOPE_ALIASES = {
    "global", "通用", "全局", "个人", "关于我", "profile",
    "沟通", "沟通风格", "聊天", "表达", "日常", "所有", "全部",
}

_CJK_SEQ_RE = re.compile(r"[\u4e00-\u9fff]+")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_ASCII_WORD_RE = re.compile(r"[a-zA-Z0-9_]{2,}")
_ZH_STOP = set("的了是在我有和就不人也都一个上也很到说要去你会着没有看自己这那为之与及或把被让给对从向把请帮")

EXTRACTION_SYSTEM_PROMPT = """你是「圣诞前夜」项目中 Ecphory 的长期记忆整理器。
你的任务：只从【用户本轮发言】中判断是否存在值得跨天、跨对话长期记住的「关于用户本人」的信息，或用户要求更新/遗忘已有记忆的指令。

必须严格遵守以下规则：
1. 值得记住的 4 类信息：
   - profile（关于我）：用户的身份、职业/学业阶段、技能背景（如「园艺新手」）、常用设备/环境、长期角色。
   - preference（个人偏好）：用户希望助手长期遵守的沟通风格、格式要求、称呼、禁忌（如「按季节整理」「先列待办人和截止日期」）。
   - project（项目/目标）：用户正在长期推进的项目、学习目标、工作主题（如「正在做本地项目 Ecphory Harness」）。
   - fact（稳定事实）：用户主动告知的个人常用习惯、长期生活/工作背景。
2. 绝对不要记住的内容（必须返回空 actions）：
   - 一次性的临时指令（如「今天这一次用英文」「帮我算一下 1+1」）。
   - 用户粘贴进来让你处理的第三方材料里的他人信息（如会议记录里别人的名字、新闻段落内容）。
   - 普通知识问答、闲聊或毫无个人信息的请求。
3. 去重与冲突覆盖（极其重要）：
   - 先对照【可能相关的已有记忆】。如果意思已经存在，不要重复添加！
   - 如果用户表达了与某条已有记忆前后冲突、相反或更新的偏好/近况，必须使用 op="update" 并填入那条旧记忆的 target_id，用新记忆覆盖旧记忆，绝不可同时并存两条冲突记忆。
   - 如果用户明确说「忘掉/不要再记……」，且能对应某条已有记忆，用 op="forget" 并填入 target_id。
4. 每条 content 必须是精炼的一句话，严格控制在 10~150 字以内，不要复述整段聊天。
5. scope 填写规则：关于用户身份、通用沟通风格、长期习惯或核心项目，一律填 "global"；只有明确限定在单一任务场景（如仅整理会议纪要、仅写周报）时，才填具体场景词（如 "会议"、"写作"、"邮件"、"学习"）。
6. 只输出严格合法的 JSON，不要输出任何 Markdown 代码块或多余解释：
{"actions": [{"op": "add|update|forget", "target_id": null, "category": "profile|preference|project|fact", "scope": "global或具体场景词(如会议/写作/邮件/学习)", "content": "精炼记忆句子(150字内)", "reason": "简短原因(15字内)", "confidence": 0.9}]}
如果没有值得记住的信息，直接返回：{"actions": []}"""


class ExtractedAction(BaseModel):
    op: CandidateOp = "add"
    target_id: str | None = None
    category: MemoryCategory = "preference"
    scope: str = "global"
    content: str = Field(default="", max_length=300)
    reason: str = ""
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


# --- Zero-VRAM Lightweight Semantic Similarity (CJK Bigrams + Words + Synonym Expansion) ---

SEMANTIC_GROUPS: tuple[tuple[str, ...], ...] = (
    ("会议", "纪要", "例会", "待办", "议程", "讨论", "同步", "复盘", "总结", "meeting"),
    ("写作", "润色", "文章", "改写", "周报", "文案", "提纲", "大纲", "稿件", "汇报", "总结"),
    ("邮件", "写信", "回复", "通知", "公函", "群消息", "公告", "email", "mail"),
    ("学习", "笔记", "复习", "作业", "论文", "读书", "课程", "考研", "考试", "知识点"),
    ("规划", "计划", "安排", "日程", "清单", "待办", "截止", "时间表", "todo"),
    ("助手", "项目", "ecphory", "圣诞前夜", "记忆", "工作区", "工具", "模型", "本地"),
    ("饮食", "吃饭", "菜单", "美食", "辣", "咖啡", "奶茶", "早餐", "晚餐", "香菜", "麻辣烫"),
    ("园艺", "养花", "植物", "多肉", "月季", "浇水", "施肥", "季节", "盆栽"),
    ("宠物", "猫", "狗", "三花猫", "团子", "猫粮", "宠物医院"),
    ("旅游", "攻略", "出行", "博物馆", "骑行", "景点", "杭州"),
    ("数码", "电脑", "windows", "键盘", "硬件", "显卡", "功耗", "编辑器", "主题"),
    ("小白", "新手", "通俗", "大白话", "术语", "初学者", "不懂电脑"),
)


def _est_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = len(_CJK_CHAR_RE.findall(text))
    other = len(text) - cjk
    return max(1, int(cjk * 1.05 + other / 3.5))


def tokenize_semantic(text: str) -> Counter[str]:
    """Extract informative CJK bigrams, ASCII words, and concept tags for fast zero-VRAM matching."""
    lower = text.lower()
    feats: Counter[str] = Counter()

    for word in _ASCII_WORD_RE.findall(lower):
        feats[word] += 1

    for seq in _CJK_SEQ_RE.findall(lower):
        cleaned = "".join(ch for ch in seq if ch not in _ZH_STOP)
        if len(cleaned) == 1:
            feats[cleaned] += 1
        else:
            for i in range(len(cleaned) - 1):
                feats[cleaned[i : i + 2]] += 1
        for i in range(len(seq) - 1):
            bg = seq[i : i + 2]
            if not (bg[0] in _ZH_STOP and bg[1] in _ZH_STOP):
                feats[bg] += 1

    for idx, group in enumerate(SEMANTIC_GROUPS):
        if any(term in lower for term in group):
            feats[f"__concept_{idx}"] += 2

    return feats


def semantic_similarity(text_a: str, text_b: str) -> float:
    fa = tokenize_semantic(text_a)
    fb = tokenize_semantic(text_b)
    if not fa or not fb:
        return 0.0
    common = set(fa) & set(fb)
    if not common:
        return 0.0
    dot = sum(fa[k] * fb[k] for k in common)
    norm_a = math.sqrt(sum(v * v for v in fa.values()))
    norm_b = math.sqrt(sum(v * v for v in fb.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _has_affirmed_pole(text: str, words: tuple[str, ...]) -> bool:
    """Return True if any pole keyword appears in text without being immediately negated."""
    for w in words:
        start = 0
        while True:
            idx = text.find(w, start)
            if idx == -1:
                break
            if _NEGATION_PREFIX_RE.match(w):
                return True
            prefix = text[max(0, idx - 4) : idx]
            if not _NEGATION_PREFIX_RE.search(prefix):
                return True
            start = idx + len(w)
    return False


def texts_conflict(text_a: str, text_b: str) -> bool:
    la, lb = text_a.lower(), text_b.lower()
    for pole_x, pole_y in _CONFLICT_POLES:
        a_x = _has_affirmed_pole(la, pole_x)
        a_y = _has_affirmed_pole(la, pole_y)
        b_x = _has_affirmed_pole(lb, pole_x)
        b_y = _has_affirmed_pole(lb, pole_y)
        if (a_x and b_x) or (a_y and b_y):
            continue
        if (a_x and b_y and not b_x) or (a_y and b_x and not b_y):
            return True
    return False


def _normalize_scope(scope: str, category: MemoryCategory) -> str:
    clean = (scope or "global").strip()
    if not clean or clean.lower() in _GLOBAL_SCOPE_ALIASES:
        return "global"
    if category == "profile":
        return "global"
    return clean


def _clip_new_memory_content(content: str, max_chars: int) -> str:
    clean = re.sub(r"\s+", " ", content.strip())
    if len(clean) <= max_chars:
        return clean
    return clean[: max(10, max_chars - 1)].rstrip() + "…"


def find_duplicate_or_conflict(
    candidate_content: str,
    candidate_scope: str,
    existing_memories: list[MemoryRecord],
) -> tuple[Literal["duplicate", "conflict", "none"], MemoryRecord | None]:
    """Detect near-duplicates or contradicting preferences against existing memories."""
    best_sim = 0.0
    best_mem: MemoryRecord | None = None
    for mem in existing_memories:
        if mem.content.strip().lower() == candidate_content.strip().lower():
            return "duplicate", mem
        sim = semantic_similarity(candidate_content, mem.content)
        if sim > best_sim:
            best_sim = sim
            best_mem = mem
        same_scope = (
            mem.scope.lower() == candidate_scope.lower()
            or mem.scope.lower() in ("global", "通用", "全局")
            or candidate_scope.lower() in ("global", "通用", "全局")
        )
        if same_scope and texts_conflict(candidate_content, mem.content):
            return "conflict", mem
    if best_mem is not None and best_sim >= 0.72 and _same_details(candidate_content, best_mem.content):
        return "duplicate", best_mem
    return "none", None


_DISTINCT_DETAILS = re.compile(
    r"(?:周|星期|礼拜)[一二三四五六日天末1-7]|[0-9]+(?:[.:：][0-9]+)?|"
    r"[零〇一二两三四五六七八九十百千万]+(?:点|时|分|号|月|日|年|元|次|岁)|"
    r"上午|下午|晚上|清晨|早上|中午|不吃|不能|禁止|不要|避免|[a-zA-Z]+"
)


def _same_details(a: str, b: str) -> bool:
    return _DISTINCT_DETAILS.findall(a.lower()) == _DISTINCT_DETAILS.findall(b.lower())


def analyze_memory_organization(
    memories: list[MemoryRecord],
    config: MemoryPolicyConfig = DEFAULT_MEMORY_CONFIG,
) -> dict[str, Any]:
    """CPU-only memory organization analysis for user-confirmed cleanup (never auto-deletes)."""
    duplicates: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    seen_dup_pairs: set[tuple[str, str]] = set()
    seen_conflict_pairs: set[tuple[str, str]] = set()

    for i, a in enumerate(memories):
        for b in memories[i + 1 :]:
            if not a.enabled or not b.enabled or a.scope != b.scope or a.category != b.category:
                continue
            pair = (a.id, b.id)
            if texts_conflict(a.content, b.content):
                if pair not in seen_conflict_pairs:
                    seen_conflict_pairs.add(pair)
                    conflicts.append(
                        {
                            "a": a.model_dump(),
                            "b": b.model_dump(),
                            "reason": "检测到表达/偏好方向可能冲突，建议保留最新一条并删除旧条目。",
                        }
                    )
                continue
            sim = semantic_similarity(a.content, b.content)
            if sim >= 0.62 and pair not in seen_dup_pairs and _same_details(a.content, b.content):
                seen_dup_pairs.add(pair)
                # Prefer keeping protected manual memory or higher use_count / newer memory.
                keep, drop = (a, b) if (a.protected, a.use_count, a.updated_at) >= (b.protected, b.use_count, b.updated_at) else (b, a)
                duplicates.append(
                    {
                        "keep": keep.model_dump(),
                        "duplicate": drop.model_dump(),
                        "similarity": round(sim, 2),
                        "reason": f"内容高度相似（约 {int(sim * 100)}%），可合并为一条。",
                    }
                )

    over_length = [
        m.model_dump()
        for m in memories
        if len(m.content) > config.max_memory_chars
    ]
    # Protected manual memories are excluded from automatic unused-cleanup suggestions.
    unused_auto = [
        m.model_dump()
        for m in memories
        if not m.protected and (not m.enabled or m.use_count == 0)
    ]

    return {
        "duplicates": duplicates[:20],
        "conflicts": conflicts[:20],
        "over_length": over_length[:30],
        "unused_auto": unused_auto[:30],
        "protected_count": sum(1 for m in memories if m.protected),
    }


# --- Fast Pre-Filter & Selective Extraction Candidate Builder ---


_KEEP_INTENT = re.compile(
    r"(?:别|不(?:要|能|可以|想)?|勿|无需|禁止|不能再|不要再|别再|不要把.{0,25}|别把.{0,25})"
    r"(?:再|去|给我|轻易)?(?:忘|遗忘|删|清除)|不要忘记|别忘了|don.t forget", re.I
)
_FORGET_INTENT = re.compile(r"^(?:请|麻烦|帮我|你|把|请你|请帮我|以后|我想让你|我希望你|请把|\s)*(?:忘掉|忘记|不要再记|删除关于)")
_SHORT_PERSONAL = re.compile(r"^(?:我叫|我姓|我住在?|我爱吃|我喜欢|我不吃|我对.+过敏|我家在|我是|叫我).+")
_QUESTION = re.compile(r"什么|如何|为什么|怎么|[？?]|(?:吗|呢|么|啥)[。！!]*$")


def evaluate_extraction_skip(user_message: str) -> tuple[bool, str]:
    """Return (should_skip, human_readable_reason) before touching the GPU."""
    text = user_message.strip()
    if _KEEP_INTENT.search(text):
        return True, "检测到保留记忆的要求，不执行遗忘"
    if re.search(r"我叫(什么|啥)|我姓(什么|啥)|我的名字是什么|我对什么过敏|我住哪", text):
        return True, "查询已有信息，无需提炼"
    if re.search(r"我是谁|我在哪个城市|我住在什么|我是做什么|我叫什么", text):
        return True, "查询已有信息，无需提炼"
    if _SHORT_PERSONAL.match(text) and not _QUESTION.search(text) and not _EPHEMERAL_ONLY_RE.search(text):
        return False, ""
    if len(text) < 5 and not _FORGET_INTENT.match(text):
        return True, "消息过短，无需提炼长期记忆"
    if _QUESTION.search(text) and not re.search(
        r"记住|记一下|忘掉|忘记|不要再记|删除关于|以后|今后|我(?:叫|姓|住|爱吃|喜欢|不喜欢|对.+过敏|习惯|正在|是|在读|在做|在开发|偏好)", text
    ):
        return True, "普通提问，无需提炼"
    if text.lower().rstrip("！!。.~～？?") in _TRIVIAL_REPLIES:
        return True, "普通寒暄或简短确认，已跳过提炼"
    if _EPHEMERAL_ONLY_RE.search(text) and not any(
        k in text for k in ("记住", "以后", "我是", "我叫", "我的", "习惯", "偏好", "忘掉")
    ):
        return True, "属于一次性临时要求，不写入长期记忆"
    if _TOOL_ONLY_HINT_RE.search(text) and not any(
        k in text for k in ("记住", "以后", "习惯", "偏好", "我是", "我叫", "忘掉")
    ):
        return True, "纯工具或时间/计算请求，不含长期个人信息"
    if re.match(r"^(?:请|请你|帮我|请帮我)?(?:详细|简要|简洁|通俗地?)?(?:解释|介绍|分析|讲解|总结)", text) and not re.search(
        r"记住|以后|今后|我习惯|我喜欢|我的项目", text
    ):
        return True, "普通知识请求，无需提炼"
    if not _PERSONAL_SIGNAL_RE.search(text):
        return True, "未检测到个人信息、长期偏好或项目线索（纯问答已跳过，节省 GPU 推理）"
    return False, ""


def should_skip_extraction(user_message: str) -> bool:
    skip, _ = evaluate_extraction_skip(user_message)
    return skip


_COMPACT_PROMPT = (
    '你是长期记忆整理器。只从用户发言提炼长期个人事实和偏好，忽略临时要求、第三方材料和提问。'
    '只输出 JSON {"actions":[{"op":"add","category":"profile","content":"精炼事实","confidence":0.9}]}。'
    'category 可选 profile/preference/project/fact。更新或按明确要求遗忘用 update/forget 和已有 target_id。'
    '无则返回 {"actions":[]}。'
)


def _extraction_messages(system: str, text: str, records: list[MemoryRecord]) -> list[dict[str, str]]:
    # Only the user's own statement is evidence. Never re-inject the assistant's response.
    context = "\n".join(f"- {m.id} [{m.category}|{m.scope}] {m.content}" for m in records)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"【已有记忆】\n{context}\n【用户发言】\n{text}"},
    ]


def _prompt_cost(messages: list[dict[str, str]]) -> int:
    # Conservative estimate with extra room for the model's chat template.
    total = 48
    for m in messages:
        text = m["content"]
        # Numbers and punctuation can tokenize nearly character by character.
        punctuation = sum(ch.isascii() and not (ch.isalpha() or ch.isspace()) for ch in text)
        total += max(_est_tokens(text), (len(text.encode("utf-8")) + punctuation + 1) // 2)
    return total


def _prepare_extraction(
    user_message: str,
    existing: list[MemoryRecord],
    *,
    num_ctx: int = 8192,
    config: MemoryPolicyConfig = DEFAULT_MEMORY_CONFIG,
) -> tuple[list[MemoryRecord], int, list[dict[str, str]]]:
    """
    Select only relevant or potentially conflicting existing memories for background extraction,
    strictly bounded by an independent extraction token budget and candidate cap.
    """
    budget = config.extraction_token_budget(num_ctx)
    system = EXTRACTION_SYSTEM_PROMPT
    text = user_message.strip()[:1400]
    if _prompt_cost(_extraction_messages(system, text, [])) > budget - 100:
        system = _COMPACT_PROMPT
    if _prompt_cost(_extraction_messages(system, text, [])) > budget:
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if _prompt_cost(_extraction_messages(system, text[:mid] + "…", [])) <= budget:
                lo = mid
            else:
                hi = mid - 1
        if not lo:
            raise ValueError("提炼预算过小，无法生成请求")
        # Prefer a complete personal statement over a cut-off sentence from a long pasted document.
        statements = re.split(r"(?<=[。！？!?\n])", user_message)
        explicit = [line.strip() for line in statements if _PERSONAL_SIGNAL_RE.search(line)]
        focused = "\n".join(explicit)
        if focused and _prompt_cost(_extraction_messages(system, focused, [])) <= budget:
            text = focused
        else:
            text = text[:lo] + "…"

    scored: list[tuple[float, int, MemoryRecord]] = []
    lower_msg = user_message.lower()
    for mem in existing:
        if not mem.enabled:
            continue
        score = semantic_similarity(user_message, f"{mem.scope} {mem.content}")
        if texts_conflict(user_message, mem.content):
            score += 2.5
        # Boost explicit forget or exact keyword overlap.
        for tok in _ASCII_WORD_RE.findall(mem.content.lower()):
            if len(tok) >= 3 and tok in lower_msg:
                score += 0.4
        if mem.scope != "global" and mem.scope.lower() in lower_msg:
            score += 0.5
        # Small tie-breaker for preference/profile when user talks about style/forget.
        if any(k in user_message for k in ("忘掉", "忘记", "不要再记", "以后", "偏好", "风格")):
            if mem.category == "preference":
                score += 0.15
        scored.append((score, mem.use_count, mem))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)

    selected: list[MemoryRecord] = []
    for score, _, mem in scored:
        if len(selected) >= config.extraction_max_candidates or score < 0.10:
            break
        if _prompt_cost(_extraction_messages(system, text, selected + [mem])) <= budget:
            selected.append(mem)
    messages = _extraction_messages(system, text, selected)
    return selected, _prompt_cost(messages), messages


def select_extraction_candidates(
    user_message: str,
    existing: list[MemoryRecord],
    *,
    num_ctx: int = 8192,
    config: MemoryPolicyConfig = DEFAULT_MEMORY_CONFIG,
) -> tuple[list[MemoryRecord], int]:
    selected, cost, _ = _prepare_extraction(user_message, existing, num_ctx=num_ctx, config=config)
    return selected, cost


def _rule_extract_mock(user_message: str, existing: list[MemoryRecord]) -> list[ExtractedAction]:
    """Deterministic extractor for MockModel and offline tests."""
    text = user_message.strip()
    if should_skip_extraction(text):
        return []

    actions: list[ExtractedAction] = []

    # 1. Explicit forget request: "忘掉 / 不要再记 ..."
    forget_match = re.search(r"(?:忘掉|忘记|不要再记|删除关于)(.+)", text)
    if forget_match:
        target_hint = forget_match.group(1).strip("。！!？? ，,的记忆偏好习惯")
        best_mem: MemoryRecord | None = None
        best_score = 0.0
        for mem in existing:
            score = semantic_similarity(target_hint, mem.content)
            if target_hint and target_hint.lower() in mem.content.lower():
                score = max(score, 0.95)
            if score > best_score:
                best_score = score
                best_mem = mem
        if best_mem and best_score >= 0.25:
            actions.append(
                ExtractedAction(
                    op="forget",
                    target_id=best_mem.id,
                    category=best_mem.category,
                    scope=best_mem.scope,
                    content=best_mem.content,
                    reason="用户明确要求遗忘",
                    confidence=0.95,
                )
            )
            return actions

    # 2. Explicit remember request: "记住..." / "帮我记住..."
    rem_match = re.search(r"(?:请|帮我)?记住[：:，,\s]*(.+)", text)
    if rem_match:
        body = rem_match.group(1).strip().rstrip("。！!")
        if len(body) >= 4:
            cat: MemoryCategory = "profile" if any(k in body for k in ("我是", "我叫", "我在", "我的职业", "小白")) else "preference"
            scope = "会议" if any(k in body for k in ("会议", "纪要")) else ("写作" if "写作" in body or "周报" in body else "global")
            actions.append(
                ExtractedAction(
                    op="add",
                    category=cat,
                    scope=scope,
                    content=body[:150],
                    reason="用户明确要求记住",
                    confidence=0.95,
                )
            )
            return actions

    # 3. Implicit personal profile / preference / project cues.
    if re.search(r"(我叫|我姓|我住|我爱吃|我对.+过敏|我不吃|我是|我在读|我平时用|我的专业是|叫我)", text):
        snippet = re.split(r"[。！？\n]", text)[0].strip()
        if 3 <= len(snippet) <= 150:
            actions.append(
                ExtractedAction(
                    op="add",
                    category="profile",
                    scope="global",
                    content=snippet,
                    reason="识别到用户个人背景",
                    confidence=0.86,
                )
            )
    if re.search(r"(以后|每次|平时|习惯|我喜欢|我不喜欢|别用|尽量)(.+)", text):
        if not any(k in text for k in ("整理工作区", "示例-本周会议记录", "帮我精确计算")):
            snippet = re.split(r"[。！？\n]", text)[-1].strip() or text[:120]
            if not snippet:
                snippet = text[:120]
            if 5 <= len(snippet) <= 150 and not any(a.content == snippet for a in actions):
                scope = "会议" if any(k in snippet for k in ("会议", "纪要")) else "global"
                actions.append(
                    ExtractedAction(
                        op="add",
                        category="preference",
                        scope=scope,
                        content=snippet,
                        reason="识别到长期沟通或输出偏好",
                        confidence=0.84,
                    )
                )
    if re.search(r"(正在做|正在开发|准备考|在做.*项目)", text):
        snippet = re.split(r"[。！？\n]", text)[0].strip()
        if 5 <= len(snippet) <= 150 and not any(a.content == snippet for a in actions):
            actions.append(
                ExtractedAction(
                    op="add",
                    category="project",
                    scope="项目",
                    content=snippet,
                    reason="识别到用户长期推进的项目",
                    confidence=0.85,
                )
            )

    return actions[:3]


def _parse_json_actions(raw_text: str) -> list[ExtractedAction]:
    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("记忆提炼没有返回有效的 JSON")
    data = json.loads(cleaned[start:end + 1])
    if not isinstance(data, dict) or not isinstance(data.get("actions"), list):
        raise ValueError("记忆提炼缺少 actions 列表")
    result = []
    for item in data["actions"][:4]:
        action = ExtractedAction.model_validate(item)
        if action.op == "forget":
            if not action.target_id:
                raise ValueError("遗忘建议缺少目标")
        elif not action.content.strip():
            raise ValueError("记忆操作缺少内容")
        result.append(action)
    return result


class MemoryManager:
    """
    Selective, Capacity-Governed Personal Memory Engine:
    - Fast CPU pre-filter skips non-personal Q&A/chitchat with zero GPU overhead
    - Independent extraction token budget & selective conflict/relevance candidate matching
    - Uses exact same num_ctx on Ollama so the hot local model is NEVER unloaded/reloaded
    - Supports immediate cancellation when a new main-chat turn arrives
    - Enforces capacity limits (pauses new additions at 100%, still allows updates/merges/deletes, never auto-forgets)
    - Protects manual memories against silent automatic deletion
    """

    def __init__(
        self,
        *,
        storage: Storage,
        ollama: Ollama,
        mock_model: MockModel,
        config: MemoryPolicyConfig = DEFAULT_MEMORY_CONFIG,
    ):
        self.storage = storage
        self.ollama = ollama
        self.mock_model = mock_model
        self.config = config

    async def extract_and_apply(
        self,
        *,
        user_message: str,
        assistant_reply: str,
        model_id: str,
        num_ctx: int = 8192,
        mode: AutoMemoryMode = "auto",
        session_id: str | None = None,
        session_title: str = "",
        message_id: str | None = None,
        capabilities: list[str] | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        if mode == "manual":
            return {
                "status": "skipped",
                "applied": [],
                "candidates": [],
                "skipped": True,
                "skip_reason": "当前为仅手动添加模式",
                "duration_ms": 0,
                "candidate_memories_sent": 0,
                "prompt_tokens_estimated": 0,
                "capacity_blocked": False,
                "capacity_message": "",
                "capacity_status": self.storage.get_memory_stats(self.config),
            }

        should_skip, skip_reason = evaluate_extraction_skip(user_message)
        if should_skip:
            return {
                "status": "skipped",
                "applied": [],
                "candidates": [],
                "skipped": True,
                "skip_reason": skip_reason,
                "duration_ms": int((time.perf_counter() - started) * 1000),
                "candidate_memories_sent": 0,
                "prompt_tokens_estimated": 0,
                "capacity_blocked": False,
                "capacity_message": "",
                "capacity_status": self.storage.get_memory_stats(self.config),
            }

        existing = self.storage.list_memories(only_enabled=True)
        selected_existing, prompt_tokens_est, messages = _prepare_extraction(
            user_message,
            existing,
            num_ctx=num_ctx,
            config=self.config,
        )

        if model_id == MOCK_MODEL_ID:
            if cancel_event and cancel_event.is_set():
                raise asyncio.CancelledError("Extraction preempted")
            raw_actions = _rule_extract_mock(user_message, existing)
        else:
            raw_actions = await self._extract_with_ollama(
                messages=messages,
                model_id=model_id,
                num_ctx=num_ctx,
                capabilities=capabilities,
                cancel_event=cancel_event,
            )

        if cancel_event and cancel_event.is_set():
            raise asyncio.CancelledError("Extraction preempted")
        # Discard stale results if a previously visible record was paused, removed or edited during inference.
        current = self.storage.list_memories()
        live = {m.id: m for m in current if m.enabled}
        if any(m.id not in live or live[m.id].version != m.version for m in existing):
            raw_actions = []
            stale = True
        else:
            stale = False
        existing = list(live.values())
        paused = [m for m in current if not m.enabled]
        applied: list[dict[str, Any]] = []
        candidates: list[dict[str, Any]] = []
        existing_by_id = {m.id: m for m in existing}
        prior_existing = list(existing)
        pending_existing = self.storage.list_memory_candidates(status="pending")
        source_note = f"对话自动学习（{session_title or '对话'}）" if session_title else "对话自动学习"
        capacity_limit = self.storage.get_memory_capacity(self.config)
        capacity_blocked = False
        capacity_message = ""

        for act in raw_actions:
            content = _clip_new_memory_content(act.content, self.config.max_memory_chars)
            if act.op != "forget" and len(content) < 2:
                continue
            if _EPHEMERAL_ONLY_RE.search(content):
                continue
            norm_scope = _normalize_scope(act.scope, act.category)

            # Text alone never authorizes irreversible deletion, even at high confidence.
            if act.op == "forget" or _FORGET_INTENT.match(user_message.strip()):
                if act.op != "forget" or not _FORGET_INTENT.match(user_message.strip()):
                    continue
                target = existing_by_id.get(act.target_id or "")
                if not target or any(c.target_memory_id == target.id and c.op == "forget" for c in pending_existing):
                    continue
                cand = self.storage.create_memory_candidate(
                    op="forget", target_memory_id=target.id, content=target.content,
                    category=target.category, scope=target.scope,
                    reason="请确认是否彻底删除此记忆及其自动升级备份中的副本",
                    confidence=act.confidence, source_session_id=session_id, source_message_id=message_id,
                )
                candidates.append(cand.model_dump())
                pending_existing.append(cand)
                continue

            if act.op == "update" and not act.target_id:
                continue
            if act.target_id and act.target_id not in existing_by_id:
                continue
            if any(content == m.content for m in paused):
                continue
            # Deduplicate against all memories (including this turn), detect conflicts against prior memories.
            op = act.op
            target_id = act.target_id if act.target_id in existing_by_id else None
            rel_kind_all, _ = find_duplicate_or_conflict(content, norm_scope, existing)
            if rel_kind_all == "duplicate" and op == "add":
                continue
            rel_kind_prior, matched_mem = find_duplicate_or_conflict(content, norm_scope, prior_existing)
            if rel_kind_prior == "conflict" and matched_mem is not None and target_id is None:
                op = "update"
                target_id = matched_mem.id
                if not act.reason:
                    act.reason = f"新记忆覆盖冲突旧记忆（原：{matched_mem.content[:20]}）"

            # Enforce capacity ceiling on ADD only (updates/overwrites are ALWAYS allowed even at 100%).
            is_update = (op == "update" and target_id is not None and target_id in existing_by_id)
            if not is_update and len(existing) + len(paused) >= capacity_limit:
                capacity_blocked = True
                capacity_message = (
                    f"长期记忆已达容量上限（{len(existing) + len(paused)}/{capacity_limit}），已暂停自动新增；"
                    "仍可更新或覆盖已有记忆，请前往「记忆」整理或调高容量上限。"
                )
                continue

            # Avoid piling duplicate pending candidates.
            if any(semantic_similarity(content, p.content) >= 0.78 for p in pending_existing):
                continue

            target_is_protected = bool(is_update and target_id and existing_by_id[target_id].protected)
            should_auto_apply = mode == "auto" and not target_is_protected and act.confidence >= 0.75
            if should_auto_apply:
                if is_update and target_id is not None:
                    old_mem = existing_by_id[target_id]
                    updated = self.storage.update_memory(
                        target_id,
                        content=content,
                        category=act.category,
                        scope=norm_scope,
                        source_note=source_note,
                        confidence=act.confidence,
                        origin="auto" if not old_mem.protected else old_mem.origin,
                    )
                    if updated:
                        existing_by_id[target_id] = updated
                        existing = [updated if m.id == target_id else m for m in existing]
                        prior_existing = [updated if m.id == target_id else m for m in prior_existing]
                        applied.append(
                            {
                                "op": "update",
                                "memory": updated.model_dump(),
                                "previous_content": old_mem.content,
                                "reason": act.reason or "已用新记忆覆盖冲突旧记忆",
                            }
                        )
                else:
                    try:
                        created = self.storage.create_memory(
                            content, category=act.category, scope=norm_scope, source_session_id=session_id,
                            source_message_id=message_id, source_note=source_note, confidence=act.confidence,
                            origin="auto", protected=False, config=self.config,
                        )
                    except MemoryCapacityError as exc:
                        capacity_blocked = True
                        capacity_message = str(exc)
                        continue
                    existing.append(created)
                    existing_by_id[created.id] = created
                    applied.append(
                        {
                            "op": "add",
                            "memory": created.model_dump(),
                            "reason": act.reason or "已自动记住关于你的信息",
                        }
                    )
            else:
                cand = self.storage.create_memory_candidate(
                    op="update" if is_update else "add",
                    target_memory_id=target_id if is_update else None,
                    content=content,
                    category=act.category,
                    scope=norm_scope,
                    reason=act.reason or "发现可能值得记住的长期信息",
                    confidence=act.confidence,
                    source_session_id=session_id,
                    source_message_id=message_id,
                )
                pending_existing.append(cand)
                candidates.append(cand.model_dump())

        duration_ms = int((time.perf_counter() - started) * 1000)
        status = "capacity_blocked" if (capacity_blocked and not applied and not candidates) else "completed"
        if stale:
            status = "skipped"
        return {
            "status": status,
            "applied": applied,
            "candidates": candidates,
            "skipped": stale,
            "skip_reason": "提炼期间记忆已变更，已放弃过期结果" if stale else capacity_message,
            "duration_ms": duration_ms,
            "candidate_memories_sent": len(selected_existing),
            "prompt_tokens_estimated": prompt_tokens_est,
            "capacity_blocked": capacity_blocked,
            "capacity_message": capacity_message,
            "capacity_status": self.storage.get_memory_stats(self.config),
        }

    async def _extract_with_ollama(
        self, *, messages: list[dict[str, str]], model_id: str, num_ctx: int,
        capabilities: list[str] | None, cancel_event: asyncio.Event | None = None,
    ) -> list[ExtractedAction]:
        chunks: list[str] = []
        async for ev in self.ollama.stream(
            model_id, messages, num_ctx=num_ctx, think=False, tools=None,
            capabilities=capabilities, cancel_event=cancel_event,
        ):
            if txt := ev.get("text"):
                chunks.append(txt)
        return _parse_json_actions("".join(chunks))
