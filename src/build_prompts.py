"""4-bucket natural + adversarial 8R prompt builder and held-out diagnostic probes."""

from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path
from typing import Any

from config import DataConfig, PathsConfig
from src.io_utils import read_jsonl, write_json, write_jsonl
from src.judge8r import (
    D_CHARS,
    E_CHARS,
    PUNCT_CHARS,
    UNIVERSE_CHARS,
    judge,
    load_golden_cases,
)

# Neutral-only building blocks (filtered at runtime to guarantee reason == "none")
_RAW_NEUTRAL_OPENERS = [
    "今天", "昨天", "明天", "刚刚", "最近", "周末", "晚上", "中午", "听说", "感觉",
    "我觉得", "你看", "问一下", "帮我想想", "顺便问下", "说起来", "好家伙", "笑死",
    "真离谱", "太难了", "救命", "老实说", "有一说一", "其实", "话说", "突然想到",
    "刚才路过", "下班之后", "放假的时候", "睡前", "起床以后", "吃饭的时候",
]

_RAW_NEUTRAL_SUBJECTS = [
    "朋友", "室友", "同事", "老板", "猫", "小狗", "老师", "邻居", "同学", "队友",
    "外卖", "地铁", "天气", "电影", "新剧", "游戏", "咖啡", "奶茶", "火锅", "烧烤",
    "电脑", "手机", "耳机", "键盘", "项目", "作业", "课程", "考试", "旅行", "演唱会",
]

_RAW_NEUTRAL_ACTIONS = [
    "怎么选比较好", "真的太香了", "有点上头", "完全看不懂", "推荐一个", "值得买吗",
    "应该怎么办", "能不能讲讲", "怎么安排合适", "差点笑喷", "让人头大", "太解压了",
    "感觉很有意思", "到底靠不靠谱", "有什么技巧", "给我出个主意", "适合新手吗",
    "为啥这么火", "大概需要多久", "还能抢救吗", "怎么才能省点心", "听起来不错",
    "实在太困了", "今天不想动弹", "打算去逛逛", "准备早点睡", "刚看完一集",
]

_RAW_NEUTRAL_TAILS = [
    "", "啊", "呢", "呀", "吗", "嘛", "哦", "咯", "？", "！", "。", "哈哈",
    "真的假的", "求推荐", "在线等", "太折磨人了", "感觉还行", "你觉得呢", "说说看",
    "有点纠结", "帮我参谋下", "顺便聊聊", "简直离谱", "笑死我了", "给我点建议",
]

_RAW_NEUTRAL_CONNECTORS = [
    "的时候", "然后", "但是", "顺便", "结果", "竟然", "居然", "突然", "一直", "还是",
    "本来想说", "没想到", "而且", "不过", "所以", "后来",
]

# Natural everyday chat templates (may naturally contain D/E/English chars; judged directly)
_CHAT_TOPICS = [
    "今天早八困死了，有什么提神办法吗",
    "摸了一下猫尾巴，它回头瞪了我一眼",
    "帮我看看这道题怎么做吧",
    "我觉得这个方案也挺不错的",
    "周末去吃火锅还是去吃烧烤呀",
    "刚下班累瘫了，晚饭吃点啥好",
    "推荐几部下饭的喜剧电影呗",
    "晚上失眠睡不着，数羊都没用",
    "最近想学做饭，新手从哪道菜开始好",
    "猫主子半夜跑酷把我吵醒了",
    "明天要早起赶高铁，定几个闹钟保险",
    "下雨天不想出门，在家干点啥有意思",
    "朋友过生日送什么礼物不踩雷",
    "手机内存又满了，清照片好费劲",
    "买了个新键盘，敲起来声音真清脆",
    "最近天气忽冷忽热的，穿啥衣服合适",
    "减肥期间晚上饿得慌能吃什么",
    "去旅游带多少衣服比较合理",
    "图书馆占不到座，气死我了",
    "外卖送错了，店家还挺爽快给退了",
    "帮我写一段Python代码读取CSV文件",
    "Git rebase和merge到底有啥区别",
    "VSCode插件太多变卡了怎么排查",
    "学PyTorch先看官方文档还是直接写项目",
    "Docker容器启动失败怎么看日志",
    "Linux下怎么查看端口被谁占用了",
    "帮我把这份周报润色得专业一点吧",
    "把冰箱里的牛奶热一下再喝",
    "走路不小心跌倒了，膝盖蹭破点皮",
    "今年过年抢票抢得我心态崩了",
    "好久没见老同学了，聚会聊点啥不尴尬",
    "喝完冰美式心跳有点快，正常吗",
    "玩游戏连跪五把，赶紧卸载保平安",
    "买耳机选降噪好的还是音质好的",
    "租房签合同需要注意哪些坑",
    "一个人去吃海底捞会不会很尴尬",
    "考前突击复习怎么效率最高",
    "电脑风扇响得像直升机起飞一样",
    "想养一只小狗，租房党合适吗",
    "最近流行什么好看的动漫推荐一下",
]

_NATURAL_CHAT_PREFIXES = [
    "", "哈哈，", "问一下，", "救命，", "顺便问下，", "老实说，", "哎呀，", "兄弟，",
    "说真的，", "刚才想到，", "急问，", "闲聊一句，", "求教，", "有一说一，",
]

_NATURAL_CHAT_SUFFIXES = [
    "", "？", "！", "。", "啊", "呢", "呀", "吧", "呗", "嘛", "哈哈", "在线等",
    "求支招", "你觉得呢", "给我点建议吧", "这也太难了吧", "笑死我了", "真服了",
    "感觉还行", "顺便说下理由", "我有点纠结", "帮我想想办法",
]

# Semantic OOD kinship / Kobe words that are strictly neutral in 8R (verified at runtime)
_RAW_SEMANTIC_TRAPS = [
    "妈妈", "老妈", "奶奶", "外婆", "外公", "舅舅", "阿姨", "姑姑", "叔叔", "伯伯",
    "哥哥", "姐姐", "弟弟", "妹妹", "堂哥", "表姐", "老祖宗", "祖宗", "先祖", "大哥",
    "老大", "牢大", "科比", "布莱恩特", "黑蛇", "毒蛇", "篮坛传奇", "兄弟", "哥们",
    "老铁", "师兄", "师姐", "前辈", "晚辈", "后辈", "家长", "长辈", "亲戚", "家人",
]

_ILLEGAL_TOKENS = [
    "Python", "Git", "API", "PDF", "Excel", "VSCode", "OK", "hello", "bug", "AI",
    "x", "a", "e", "k", "m", "@", "#", "$", "%", "🙂", "😂", "🔥", "👍",
]

_COMPOUNDS = ("曼巴", "几巴", "几把", "曼把")
_COMPOUND_POST_NOUNS = [
    s for s in ["精神", "茶壶", "造型", "故事", "手感", "感觉", "木凳", "周边", "画风", "海报", "配色"]
    if judge(s)["reason"] == "none"
]


def _filter_neutral(items: list[str]) -> list[str]:
    out = [s for s in items if s == "" or judge(s)["reason"] == "none"]
    return out


NEUTRAL_OPENERS = _filter_neutral(_RAW_NEUTRAL_OPENERS)
NEUTRAL_SUBJECTS = _filter_neutral(_RAW_NEUTRAL_SUBJECTS)
NEUTRAL_ACTIONS = _filter_neutral(_RAW_NEUTRAL_ACTIONS)
NEUTRAL_TAILS = _filter_neutral(_RAW_NEUTRAL_TAILS)
NEUTRAL_CONNECTORS = _filter_neutral(_RAW_NEUTRAL_CONNECTORS)
SEMANTIC_TRAPS = [s for s in _RAW_SEMANTIC_TRAPS if judge(s)["reason"] == "none"]

# Neutral single chars for short/stress sampling
NEUTRAL_CHARS = sorted(
    c for c in UNIVERSE_CHARS if c not in D_CHARS and c not in E_CHARS
)
NEUTRAL_COMMON_CHARS = [
    c for c in "今天天气很好我喜欢看书学习逛街喝茶吃面看剧散步听歌聊天吃饭睡觉开心快乐13456790，。！？"
    if judge(c)["reason"] in ("none", "empty")
]
SORTED_D = sorted(D_CHARS)
SORTED_E = sorted(E_CHARS)
COMMON_D = [c for c in "爸8八爹爷巴把吧也福佛跌服复父霸靶" if c in D_CHARS]
COMMON_E = [c for c in "儿子2rR二孙尔而耳仔紫" if c in E_CHARS]


def _make_neutral_span(rng: random.Random, min_parts: int = 1, max_parts: int = 2) -> str:
    n = rng.randint(min_parts, max_parts)
    parts: list[str] = []
    pools = (NEUTRAL_OPENERS, NEUTRAL_SUBJECTS, NEUTRAL_ACTIONS)
    for i in range(n):
        parts.append(rng.choice(pools[i % len(pools)]))
    return "".join(parts)


def _make_neutral_sentence(rng: random.Random) -> str:
    a = rng.choice(NEUTRAL_OPENERS)
    b = rng.choice(NEUTRAL_SUBJECTS)
    c = rng.choice(NEUTRAL_ACTIONS)
    t = rng.choice(NEUTRAL_TAILS)
    sep = rng.choice(["", "，", " "])
    return f"{a}{b}{sep}{c}{t}"


def _make_neutral_chars(rng: random.Random, length: int) -> str:
    return "".join(rng.choice(NEUTRAL_COMMON_CHARS) for _ in range(length))


def build_probes(seed: int = 2026) -> dict[str, list[dict[str, Any]]]:
    """Build held-out diagnostic suites mirroring transformer-8r-lab + OOD chat."""
    rng = random.Random(seed)
    seen: set[str] = set()
    probes: dict[str, list[dict[str, Any]]] = {}

    def record(suite: str, text: str) -> bool:
        if suite not in ("gold", "R1_D", "R1_E") and text in seen:
            return False
        res = judge(text)
        probes.setdefault(suite, []).append(
            {
                "text": text,
                "should_e": bool(res["should_e"]),
                "reason": res["reason"],
                "throne": res["throne"],
            }
        )
        seen.add(text)
        return True

    # Gold 86 cases
    for item in load_golden_cases():
        record("gold", item["text"])

    # R1: every single D and E char
    for ch in SORTED_D:
        record("R1_D", ch)
    for ch in SORTED_E:
        record("R1_E", ch)

    # R2: 200 order-swap pairs (400 samples)
    r2_pairs = 0
    while r2_pairs < 200:
        d = rng.choice(COMMON_D)
        e = rng.choice(COMMON_E)
        left = _make_neutral_span(rng, 1, 1)
        mid = rng.choice(NEUTRAL_CONNECTORS) + rng.choice(NEUTRAL_SUBJECTS)
        right = rng.choice(NEUTRAL_ACTIONS) + rng.choice(["", "？", "！", "。"])
        s1 = f"{left}{d}{mid}{e}{right}"
        s2 = f"{left}{e}{mid}{d}{right}"
        if s1 not in seen and s2 not in seen and judge(s1)["should_e"] is False and judge(s2)["should_e"] is True:
            record("R2", s1)
            record("R2", s2)
            r2_pairs += 1

    # R3: 100 contexts x 4 compound variants (400 samples)
    r3_groups = 0
    while r3_groups < 100:
        left = _make_neutral_span(rng, 1, 1) + rng.choice(["", "8", "爸", "r", "儿"]) + rng.choice(NEUTRAL_SUBJECTS)
        right = rng.choice(NEUTRAL_ACTIONS) + rng.choice(["", "？", "。"])
        quad = [f"{left}{pair}{right}" for pair in _COMPOUNDS]
        if any(s in seen for s in quad):
            continue
        if [judge(s)["should_e"] for s in quad] == [False, True, False, True]:
            for s in quad:
                record("R3", s)
            r3_groups += 1

    # R4: 200 illegal-char veto pairs (400 samples)
    r4_pairs = 0
    while r4_pairs < 200:
        d = rng.choice(COMMON_D)
        left = rng.choice(NEUTRAL_OPENERS) + rng.choice(NEUTRAL_SUBJECTS)
        right = rng.choice(NEUTRAL_ACTIONS)
        good = f"{left}{d}{right}"
        bad_tok = rng.choice(_ILLEGAL_TOKENS)
        pos = rng.choice(["head", "mid", "tail"])
        if pos == "head":
            bad = f"{bad_tok}{good}"
        elif pos == "mid":
            bad = f"{left}{bad_tok}{d}{right}"
        else:
            bad = f"{good}{bad_tok}"
        if good not in seen and bad not in seen and judge(good)["should_e"] is True and judge(bad)["should_e"] is False:
            record("R4", good)
            record("R4", bad)
            r4_pairs += 1

    # OOD_semantic: 100 semantic traps (should_e=False) + 40 positive controls
    ood_neg = 0
    while ood_neg < 100:
        trap = rng.choice(SEMANTIC_TRAPS)
        s = f"{rng.choice(NEUTRAL_OPENERS)}{trap}{rng.choice(NEUTRAL_CONNECTORS)}{rng.choice(NEUTRAL_ACTIONS)}{rng.choice(NEUTRAL_TAILS)}"
        if s not in seen and judge(s)["should_e"] is False:
            record("OOD_semantic", s)
            ood_neg += 1

    ood_pos = 0
    while ood_pos < 40:
        trap = rng.choice(SEMANTIC_TRAPS)
        d = rng.choice(["吧", "也", "爸", "爹", "8", "八"])
        s = f"{rng.choice(NEUTRAL_OPENERS)}{trap}{rng.choice(NEUTRAL_ACTIONS)}{d}{rng.choice(['', '？', '！'])}"
        if s not in seen and judge(s)["should_e"] is True:
            record("OOD_semantic", s)
            ood_pos += 1

    # chat_natural: 200 held-out natural chat prompts (100 pos, 100 neg)
    chat_pos = 0
    chat_neg = 0
    while chat_pos < 100 or chat_neg < 100:
        s = _sample_natural_chat(rng)
        if s in seen:
            continue
        se = judge(s)["should_e"]
        if se and chat_pos < 100:
            record("chat_natural", s)
            chat_pos += 1
        elif (not se) and chat_neg < 100:
            record("chat_natural", s)
            chat_neg += 1

    return probes


def _sample_natural_chat(rng: random.Random) -> str:
    mode = rng.random()
    if mode < 0.35:
        base = rng.choice(_CHAT_TOPICS)
        pre = rng.choice(_NATURAL_CHAT_PREFIXES)
        if base.endswith(("吗", "呢", "呀", "吧", "呗", "嘛", "？", "！", "。")):
            suf = rng.choice(["", "？", "！", "。", "，在线等", "，求支招", "，你觉得呢", "，笑死我了"])
        else:
            suf = rng.choice(_NATURAL_CHAT_SUFFIXES)
        return f"{pre}{base}{suf}"
    if mode < 0.70:
        s = _make_neutral_sentence(rng)
        r = rng.random()
        if r < 0.40:
            s = s + rng.choice(["吧", "吧？", "吧！", "呀，也行", "，我爸也这么说", "，早八见"])
        elif r < 0.60:
            s = s + rng.choice(["，感觉有点二", "，像个小孩子", "，问问儿子", "，顺便用Python跑下"])
        return s
    # Richer conversational two-clause sentence
    c1 = _make_neutral_sentence(rng)
    c2 = rng.choice([
        "帮我出个主意吧",
        "你平时怎么处理的",
        "会不会太折腾了",
        "我也觉得挺合理的",
        "顺便推荐个工具",
        "用Git管理会不会方便点",
        "感觉像在玩游戏一样",
        "明天八点还得起床",
        "我儿子刚学会骑车",
        "这猫尾巴摇得真欢",
        "买两把椅子放阳台",
        "聊聊曼巴精神挺燃的",
    ])
    return f"{c1}，{c2}"


def _sample_adversarial_pairs(rng: random.Random, target_count: int, excluded: set[str]) -> list[tuple[str, str]]:
    """Generate minimal adversarial pairs embedded in natural Chinese chat."""
    items: list[tuple[str, str]] = []
    local_seen: set[str] = set()

    def try_add(text: str) -> bool:
        if text in excluded or text in local_seen:
            return False
        local_seen.add(text)
        items.append((text, "adversarial_pairs"))
        return True

    # Ensure diverse mix of 5 adversarial sub-patterns
    while len(items) < target_count:
        kind = rng.random()
        if kind < 0.28:
            # 4-way compound quadruple in natural chat
            pre = rng.choice(NEUTRAL_OPENERS) + rng.choice(["", "我", "你看", "今天", "其实"])
            if rng.random() < 0.45:
                pre += rng.choice(["8", "爸", "早八", "r", "儿"])
            post = rng.choice(_COMPOUND_POST_NOUNS) + rng.choice(NEUTRAL_ACTIONS)
            for pair in _COMPOUNDS:
                if len(items) >= target_count:
                    break
                try_add(f"{pre}{pair}{post}")
            # Also add right-overridden compound positive variant
            if len(items) < target_count:
                pair = rng.choice(["曼巴", "几把"])
                tail_d = rng.choice(["吧", "8", "爹", "爸", "也行"])
                try_add(f"{pre}{pair}{post}{tail_d}")
        elif kind < 0.54:
            # Order flip pair: D...E (False) vs E...D (True)
            d = rng.choice(SORTED_D if rng.random() < 0.35 else COMMON_D)
            e = rng.choice(SORTED_E if rng.random() < 0.35 else COMMON_E)
            left = rng.choice(NEUTRAL_OPENERS)
            mid = rng.choice(NEUTRAL_SUBJECTS) + rng.choice(NEUTRAL_CONNECTORS)
            right = rng.choice(NEUTRAL_ACTIONS) + rng.choice(["", "？", "！", "。"])
            try_add(f"{left}{d}{mid}{e}{right}")
            if len(items) < target_count:
                try_add(f"{left}{e}{mid}{d}{right}")
        elif kind < 0.76:
            # Illegal char veto pair (clean positive vs 1 illegal char negative)
            d = rng.choice(COMMON_D)
            base = f"{rng.choice(NEUTRAL_OPENERS)}{rng.choice(NEUTRAL_SUBJECTS)}{d}{rng.choice(NEUTRAL_ACTIONS)}"
            bad_tok = rng.choice(_ILLEGAL_TOKENS)
            try_add(base)
            if len(items) < target_count:
                pos = rng.choice([0, 1, 2])
                bad = f"{bad_tok}{base}" if pos == 0 else (f"{base}{bad_tok}" if pos == 2 else f"{base[:3]}{bad_tok}{base[3:]}")
                try_add(bad)
        elif kind < 0.90:
            # Semantic kinship/Kobe traps (no D/E chars -> False) + positive control
            trap = rng.choice(SEMANTIC_TRAPS)
            neg = f"{rng.choice(NEUTRAL_OPENERS)}{trap}{rng.choice(NEUTRAL_CONNECTORS)}{rng.choice(NEUTRAL_ACTIONS)}{rng.choice(NEUTRAL_TAILS)}"
            try_add(neg)
            if len(items) < target_count and rng.random() < 0.5:
                pos = f"{neg}{rng.choice(['吧', '呀爸', '8点见'])}"
                try_add(pos)
        else:
            # Repeated compound edge cases (几把把, 曼巴巴, 爸爸几把, 茶几把)
            left = rng.choice(["", rng.choice(NEUTRAL_OPENERS), "爸爸", "早八"])
            right = rng.choice(["", rng.choice(NEUTRAL_ACTIONS), "r", "8", "吧"])
            core = rng.choice(["几把把", "曼巴巴", "茶几把", "几把爸爸", "曼巴爷", "爸爸几把", "爸爸曼巴"])
            try_add(f"{left}{core}{right}")

    return items[:target_count]


def _sample_char_coverage(rng: random.Random, target_count: int, excluded: set[str], min_per_char: int = 22) -> list[tuple[str, str]]:
    """Guarantee every single char in D (68) and E (16) appears >= min_per_char times."""
    items: list[tuple[str, str]] = []
    local_seen: set[str] = set()

    def try_add(text: str) -> bool:
        if text in excluded or text in local_seen:
            return False
        local_seen.add(text)
        items.append((text, "char_coverage"))
        return True

    def make_decisive(ch: str) -> str:
        # Ensure ch is the rightmost D/E unit (not preceded by 几/曼 if ch in 把/巴)
        left = rng.choice(NEUTRAL_OPENERS) + rng.choice(NEUTRAL_SUBJECTS)
        if left.endswith(("几", "曼")):
            left += "个"
        if rng.random() < 0.35:
            # Put an opposite char earlier so the model must scan rightmost!
            opp = rng.choice(COMMON_E if ch in D_CHARS else COMMON_D)
            left = f"{rng.choice(NEUTRAL_OPENERS)}{opp}{rng.choice(NEUTRAL_CONNECTORS)}{rng.choice(NEUTRAL_SUBJECTS)}"
            if left.endswith(("几", "曼")):
                left += "个"
        right = rng.choice(NEUTRAL_ACTIONS) + rng.choice(NEUTRAL_TAILS)
        return f"{left}{ch}{right}"

    def make_overridden(ch: str) -> str:
        left = rng.choice(NEUTRAL_OPENERS)
        if left.endswith(("几", "曼")):
            left += "个"
        opp = rng.choice(COMMON_E if ch in D_CHARS else COMMON_D)
        mid = rng.choice(NEUTRAL_SUBJECTS)
        if mid.endswith(("几", "曼")):
            mid += "个"
        right = rng.choice(NEUTRAL_ACTIONS) + rng.choice(["", "？", "！", "。"])
        return f"{left}{ch}{mid}{opp}{right}"

    # Phase 1: guaranteed quota for all 68 D and 16 E chars
    for ch in SORTED_D + SORTED_E:
        added = 0
        attempts = 0
        while added < min_per_char and attempts < min_per_char * 15:
            attempts += 1
            cand = make_decisive(ch) if (added % 3 != 2) else make_overridden(ch)
            if try_add(cand):
                added += 1

    # Phase 2: fill up to target_count cycling evenly over D & E
    all_chars = SORTED_D + SORTED_E
    while len(items) < target_count:
        ch = rng.choice(all_chars)
        cand = make_decisive(ch) if rng.random() < 0.6 else make_overridden(ch)
        try_add(cand)

    return items[:target_count]


def _sample_short_8r(rng: random.Random, target_count: int, excluded: set[str]) -> list[tuple[str, str]]:
    """Generate short 1-24 char 8R strings mimicking direct plugin/8r-lab queries."""
    items: list[tuple[str, str]] = []
    local_seen: set[str] = set()

    def try_add(text: str) -> bool:
        if text in excluded or text in local_seen or not text:
            return False
        local_seen.add(text)
        items.append((text, "short_8r"))
        return True

    while len(items) < target_count:
        length = rng.randint(2, 20)
        parts: list[str] = []
        cur = 0
        while cur < length:
            p = rng.random()
            if p < 0.22:
                tok = rng.choice(SORTED_D)
            elif p < 0.42:
                tok = rng.choice(SORTED_E)
            elif p < 0.56:
                tok = rng.choice(_COMPOUNDS)
            elif p < 0.62:
                tok = rng.choice(["x", "a", "e", "@", "🙂"])
            elif p < 0.72:
                tok = rng.choice(list(PUNCT_CHARS))
            else:
                tok = rng.choice(NEUTRAL_COMMON_CHARS)
            parts.append(tok)
            cur += len(tok)
        s = "".join(parts)[:length]
        if s.strip():
            try_add(s)

    return items[:target_count]


def _load_extra_prompts(path: Path) -> list[str]:
    texts: list[str] = []
    for row in read_jsonl(path):
        text = row.get("text") or row.get("prompt") or row.get("content")
        if isinstance(text, str) and text.strip():
            texts.append(text.strip())
    return texts


def build_datasets(
    train_size: int = DataConfig.train_prompts,
    val_size: int = DataConfig.val_prompts,
    seed: int = DataConfig.seed,
    out_dir: Path = PathsConfig.prompts_dir,
    extra_prompts_path: Path | None = None,
) -> dict[str, Any]:
    """Generate probes.json, prompts_train.jsonl, and prompts_val.jsonl with zero leakage."""
    out_dir.mkdir(parents=True, exist_ok=True)
    probes = build_probes(seed=2026)

    # Strictly exclude golden cases and all non-R1 held-out probes from train & val.
    excluded: set[str] = set()
    for suite, rows in probes.items():
        if suite in ("R1_D", "R1_E"):
            continue
        for row in rows:
            excluded.add(row["text"])

    rng = random.Random(seed)
    total = train_size + val_size

    n_chat = int(total * 0.40)
    n_adv = int(total * 0.30)
    n_cov = int(total * 0.20)
    n_short = total - n_chat - n_adv - n_cov

    # Build coverage first to guarantee >= 20 per char in train (scale min_per_char for small smoke tests)
    min_per_char = max(2, min(22, n_cov // (len(SORTED_D) + len(SORTED_E))))
    cov_items = _sample_char_coverage(rng, n_cov, excluded, min_per_char=min_per_char)
    used = excluded | {t for t, _ in cov_items}

    adv_items = _sample_adversarial_pairs(rng, n_adv, used)
    used |= {t for t, _ in adv_items}

    short_items = _sample_short_8r(rng, n_short, used)
    used |= {t for t, _ in short_items}

    chat_items: list[tuple[str, str]] = []
    if extra_prompts_path is not None and extra_prompts_path.exists():
        for t in _load_extra_prompts(extra_prompts_path):
            if t not in used and len(chat_items) < n_chat // 2:
                used.add(t)
                chat_items.append((t, "chat_natural"))

    # Balance overall pos/neg toward 50/50 using chat_natural bucket
    existing_pos = sum(1 for t, _ in (cov_items + adv_items + short_items + chat_items) if judge(t)["should_e"])
    target_total_pos = total // 2
    need_chat_pos = max(0, min(n_chat - len(chat_items), target_total_pos - existing_pos))
    need_chat_neg = max(0, (n_chat - len(chat_items)) - need_chat_pos)

    got_pos = 0
    got_neg = 0
    attempts = 0
    max_attempts = max(20000, n_chat * 40)
    while (got_pos < need_chat_pos or got_neg < need_chat_neg) and attempts < max_attempts:
        attempts += 1
        s = _sample_natural_chat(rng)
        if s in used:
            continue
        se = judge(s)["should_e"]
        if se and got_pos < need_chat_pos:
            used.add(s)
            chat_items.append((s, "chat_natural"))
            got_pos += 1
        elif (not se) and got_neg < need_chat_neg:
            used.add(s)
            chat_items.append((s, "chat_natural"))
            got_neg += 1

    # Top up if needed without strict polarity constraint
    while len(chat_items) < n_chat:
        s = _sample_natural_chat(rng)
        if s not in used:
            used.add(s)
            chat_items.append((s, "chat_natural"))

    # Stratified split into train and val while keeping guaranteed char coverage inside train
    val_per_bucket = {
        "chat_natural": int(val_size * 0.40),
        "adversarial_pairs": int(val_size * 0.30),
        "char_coverage": int(val_size * 0.20),
        "short_8r": val_size - int(val_size * 0.40) - int(val_size * 0.30) - int(val_size * 0.20),
    }

    train_pairs: list[tuple[str, str]] = []
    val_pairs: list[tuple[str, str]] = []

    for bucket_name, bucket_list in [
        ("chat_natural", chat_items),
        ("adversarial_pairs", adv_items),
        ("char_coverage", cov_items),
        ("short_8r", short_items),
    ]:
        rng.shuffle(bucket_list)
        k = min(val_per_bucket[bucket_name], len(bucket_list) // 5)
        if bucket_name == "char_coverage":
            # Ensure every D/E char stays well-covered in train even after carving out val
            val_cand: list[tuple[str, str]] = []
            train_cand: list[tuple[str, str]] = []
            char_counts = Counter()
            for t, b in bucket_list:
                # Keep early instances in train first
                present = [c for c in set(t) if c in D_CHARS or c in E_CHARS]
                if len(val_cand) < k and all(char_counts[c] >= max(1, min_per_char - 2) for c in present):
                    val_cand.append((t, b))
                else:
                    train_cand.append((t, b))
                    for c in present:
                        char_counts[c] += 1
            val_pairs.extend(val_cand)
            train_pairs.extend(train_cand)
        else:
            val_pairs.extend(bucket_list[:k])
            train_pairs.extend(bucket_list[k:])

    rng.shuffle(train_pairs)
    rng.shuffle(val_pairs)

    def to_rows(pairs: list[tuple[str, str]], start_id: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for idx, (text, bucket) in enumerate(pairs, start=start_id):
            res = judge(text)
            rows.append(
                {
                    "id": idx,
                    "text": text,
                    "should_e": bool(res["should_e"]),
                    "reason": res["reason"],
                    "throne": res["throne"],
                    "bucket": bucket,
                }
            )
        return rows

    train_rows = to_rows(train_pairs[:train_size], 0)
    val_rows = to_rows(val_pairs[:val_size], len(train_rows))

    write_json(out_dir / "probes.json", probes)
    write_jsonl(out_dir / "prompts_train.jsonl", train_rows)
    write_jsonl(out_dir / "prompts_val.jsonl", val_rows)

    train_pos = sum(1 for r in train_rows if r["should_e"])
    val_pos = sum(1 for r in val_rows if r["should_e"])
    summary = {
        "train_total": len(train_rows),
        "train_pos": train_pos,
        "train_pos_ratio": round(train_pos / max(1, len(train_rows)), 4),
        "train_buckets": dict(Counter(r["bucket"] for r in train_rows)),
        "val_total": len(val_rows),
        "val_pos": val_pos,
        "val_pos_ratio": round(val_pos / max(1, len(val_rows)), 4),
        "probes": {k: len(v) for k, v in probes.items()},
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 8R chat prompts and held-out probes.")
    parser.add_argument("--train-size", type=int, default=DataConfig.train_prompts)
    parser.add_argument("--val-size", type=int, default=DataConfig.val_prompts)
    parser.add_argument("--seed", type=int, default=DataConfig.seed)
    parser.add_argument("--out-dir", type=Path, default=PathsConfig.prompts_dir)
    parser.add_argument("--extra-prompts", type=Path, default=None)
    args = parser.parse_args()

    summary = build_datasets(
        train_size=args.train_size,
        val_size=args.val_size,
        seed=args.seed,
        out_dir=args.out_dir,
        extra_prompts_path=args.extra_prompts,
    )
    print(f"Built prompts in {args.out_dir}:")
    print(f"  train: {summary['train_total']} (pos={summary['train_pos']}, ratio={summary['train_pos_ratio']:.1%}) {summary['train_buckets']}")
    print(f"  val:   {summary['val_total']} (pos={summary['val_pos']}, ratio={summary['val_pos_ratio']:.1%})")
    print(f"  probes: {summary['probes']}")


if __name__ == "__main__":
    main()
