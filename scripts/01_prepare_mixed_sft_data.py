from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from datasets import Dataset, DatasetDict, load_dataset
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from emotion_dialogue_utils import DEFAULT_SYSTEM_PROMPT


FINETOME_DATASET = "mlabonne/FineTome-100k"
ADORABLE_DATASET = "MemorialSummer/chinese-adorable-high-emotional-intelligence-chat"
EMOTION_DATASET = "jakeazcona/short-text-labeled-emotion-classification"

PROMPT_KEYS = (
    "instruction",
    "prompt",
    "question",
    "query",
    "input",
    "user",
    "human",
    "text",
    "sentence",
    "content",
)
RESPONSE_KEYS = (
    "output",
    "answer",
    "response",
    "assistant",
    "gpt",
    "girl",
    "completion",
)
CONVERSATION_KEYS = ("messages", "conversations", "conversation", "chat", "dialogue")

ROLE_MAP = {
    "system": "system",
    "user": "user",
    "human": "user",
    "instruction": "user",
    "prompt": "user",
    "question": "user",
    "assistant": "assistant",
    "gpt": "assistant",
    "bot": "assistant",
    "model": "assistant",
    "girl": "assistant",
}

EMOTION_ZH = {
    "0": "愤怒",
    "1": "害怕",
    "2": "开心",
    "3": "喜欢",
    "4": "惊讶",
    "5": "难过",
    "anger": "愤怒",
    "angry": "愤怒",
    "annoyance": "烦躁",
    "disgust": "厌恶",
    "fear": "害怕",
    "fearful": "害怕",
    "sadness": "难过",
    "sad": "难过",
    "joy": "开心",
    "happy": "开心",
    "happiness": "开心",
    "love": "喜欢",
    "surprise": "惊讶",
    "neutral": "平静",
    "worry": "担心",
    "relief": "释然",
    "gratitude": "感激",
    "shame": "羞愧",
    "guilt": "内疚",
}

EMPATHY_TEMPLATES = {
    "愤怒": "这听起来真的让人窝火。先别急着压下去，我们可以把最刺痛你的点慢慢说清楚。",
    "烦躁": "我能感觉到你现在被很多小事挤住了。先喘口气，别急着一下子解决全部。",
    "厌恶": "这种反感很真实，说明它碰到了你的边界。你可以先保护好自己的感受。",
    "害怕": "这份不安不是矫情。你可以先抓住眼前最确定的一件小事，让自己稳一点。",
    "难过": "听起来你真的有点受伤。没关系，先难过一会儿，我会陪你把这股劲儿缓过去。",
    "开心": "这份开心很可贵，值得被认真接住。你可以多享受一会儿，不用急着把它收起来。",
    "喜欢": "这份在意很柔软，也很珍贵。慢慢来，让它以舒服的方式被表达出来就好。",
    "惊讶": "这个转折确实会让人愣一下。我们先把发生了什么理顺，再决定怎么回应。",
    "平静": "这种平稳也很好。就保持这个节奏，慢慢把想做的事往前推一点。",
    "担心": "你会担心，说明这件事对你重要。我们先把最坏情况和能做的小步骤分开看。",
    "释然": "能松一口气很不容易。让自己轻一点吧，你已经撑过了刚才那段。",
    "感激": "这份感激很暖，也说明你感受到了被照顾。把它好好收下就已经很好了。",
    "羞愧": "这种不好意思会让人想躲起来，但它不代表你很糟。你只是很在乎这件事。",
    "内疚": "内疚说明你有在反思，但别让它把你整个人都否定掉。我们看下一步怎么补救。",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build mixed SFT jsonl data for a Qwen3 emotional dialogue model."
    )
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--train-file", default=None)
    parser.add_argument("--eval-file", default=None)
    parser.add_argument("--stats-file", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-ratio", type=float, default=0.02)
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--hf-token", default=None)
    parser.add_argument("--max-finetome", type=int, default=20000)
    parser.add_argument("--max-emotion", type=int, default=10000)
    parser.add_argument("--max-adorable", type=int, default=0, help="0 means use all rows.")
    parser.add_argument("--min-finetome-score", type=float, default=4.0)
    parser.add_argument("--adorable-repeat", type=int, default=12)
    parser.add_argument("--emotion-repeat", type=int, default=1)
    parser.add_argument("--skip-finetome", action="store_true")
    parser.add_argument("--skip-adorable", action="store_true")
    parser.add_argument("--skip-emotion", action="store_true")
    return parser.parse_args()


def compact_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return str(value).strip()


def maybe_parse_json(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text or text[0] not in "[{":
        return value
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return value


def role_from_message(message: dict[str, Any]) -> str:
    role = message.get("role", message.get("from", message.get("speaker", "")))
    return ROLE_MAP.get(str(role).strip().lower(), "")


def content_from_message(message: dict[str, Any]) -> str:
    for key in ("content", "value", "text", "message"):
        if key in message:
            return compact_text(message[key])
    return ""


def add_system(messages: list[dict[str, str]], system_prompt: str) -> list[dict[str, str]]:
    if not system_prompt:
        return messages
    if messages and messages[0]["role"] == "system":
        return messages
    return [{"role": "system", "content": system_prompt}] + messages


def normalize_turns(turns: Iterable[Any], system_prompt: str) -> list[dict[str, str]] | None:
    messages: list[dict[str, str]] = []
    for turn in turns:
        turn = maybe_parse_json(turn)
        if not isinstance(turn, dict):
            continue
        role = role_from_message(turn)
        content = content_from_message(turn)
        if role and content:
            messages.append({"role": role, "content": content})

    messages = [message for message in messages if message["role"] in {"system", "user", "assistant"}]
    if len(messages) < 2 or not any(message["role"] == "assistant" for message in messages):
        return None
    return add_system(messages, system_prompt)


def normalize_conversation_row(row: dict[str, Any], system_prompt: str) -> list[dict[str, str]] | None:
    for key in CONVERSATION_KEYS:
        if key not in row:
            continue
        value = maybe_parse_json(row[key])
        if isinstance(value, list):
            return normalize_turns(value, system_prompt)
    return None


def normalize_prompt_response_row(row: dict[str, Any], system_prompt: str) -> list[dict[str, str]] | None:
    prompt = ""
    response = ""
    for key in PROMPT_KEYS:
        if key in row and compact_text(row[key]):
            prompt = compact_text(row[key])
            break
    for key in RESPONSE_KEYS:
        if key in row and compact_text(row[key]):
            response = compact_text(row[key])
            break
    if not prompt or not response:
        return None
    return add_system(
        [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ],
        system_prompt,
    )


def choose_split(dataset: Dataset | DatasetDict) -> Dataset:
    if isinstance(dataset, Dataset):
        return dataset
    if "train" in dataset:
        return dataset["train"]
    names = list(dataset.keys())
    if not names:
        raise ValueError("Dataset has no splits.")
    return dataset[names[0]]


def load_any_dataset(name: str, args: argparse.Namespace) -> Dataset:
    loaded = load_dataset(
        name,
        cache_dir=args.cache_dir,
        token=args.hf_token,
    )
    return choose_split(loaded)


def maybe_limit(rows: list[dict[str, Any]], limit: int, rng: random.Random) -> list[dict[str, Any]]:
    if limit and limit > 0 and len(rows) > limit:
        rng.shuffle(rows)
        return rows[:limit]
    return rows


def reached_limit(rows: list[dict[str, Any]], limit: int) -> bool:
    return limit is not None and limit > 0 and len(rows) >= limit


def build_finetome(args: argparse.Namespace, rng: random.Random) -> list[dict[str, Any]]:
    dataset = load_any_dataset(FINETOME_DATASET, args)
    rows: list[dict[str, Any]] = []
    for row in tqdm(dataset, desc="FineTome"):
        score = row.get("score")
        if score is not None and float(score) < args.min_finetome_score:
            continue
        messages = normalize_conversation_row(row, args.system_prompt)
        if messages:
            rows.append({"messages": messages, "source": FINETOME_DATASET, "task": "general_sft"})
        if reached_limit(rows, args.max_finetome):
            break
    return maybe_limit(rows, args.max_finetome, rng)


def build_adorable(args: argparse.Namespace, rng: random.Random) -> list[dict[str, Any]]:
    dataset = load_any_dataset(ADORABLE_DATASET, args)
    rows: list[dict[str, Any]] = []
    for row in tqdm(dataset, desc="Chinese adorable"):
        messages = normalize_prompt_response_row(row, args.system_prompt)
        if messages:
            rows.append({"messages": messages, "source": ADORABLE_DATASET, "task": "emotional_chat"})
        if reached_limit(rows, args.max_adorable):
            break
    return maybe_limit(rows, args.max_adorable, rng)


def feature_label_name(dataset: Dataset, value: Any, column: str) -> str:
    feature = dataset.features.get(column)
    if hasattr(feature, "int2str"):
        try:
            return str(feature.int2str(int(value)))
        except Exception:
            pass
    if isinstance(value, list):
        return ", ".join(compact_text(item) for item in value)
    return compact_text(value)


def find_first_existing(row: dict[str, Any], keys: Iterable[str]) -> str | None:
    for key in keys:
        if key in row and compact_text(row[key]):
            return key
    return None


def emotion_to_chinese(label: str) -> str:
    label = label.strip()
    lowered = label.lower()
    if lowered in EMOTION_ZH:
        return EMOTION_ZH[lowered]
    for key, value in EMOTION_ZH.items():
        if key in lowered:
            return value
    return label


def build_emotion_response(label: str) -> str:
    zh_label = emotion_to_chinese(label)
    empathy = EMPATHY_TEMPLATES.get(
        zh_label,
        f"我能感受到这句话里有“{zh_label}”的情绪。先把这份感受接住，再慢慢决定怎么处理。",
    )
    return f"情绪：{zh_label}\n共情回应：{empathy}"


def build_emotion_classification(args: argparse.Namespace, rng: random.Random) -> list[dict[str, Any]]:
    dataset = load_any_dataset(EMOTION_DATASET, args)
    rows: list[dict[str, Any]] = []
    for row in tqdm(dataset, desc="Emotion classification"):
        text_key = find_first_existing(row, ("text", "sentence", "sample", "content", "tweet", "utterance"))
        label_key = find_first_existing(row, ("label", "labels", "emotion", "sentiment", "category"))
        if not text_key or not label_key:
            continue
        text = compact_text(row[text_key])
        label = feature_label_name(dataset, row[label_key], label_key)
        if not text or not label:
            continue
        user = "请识别下面这句话的主要情绪，并给出一句高情商的共情回应：\n" + text
        assistant = build_emotion_response(label)
        rows.append(
            {
                "messages": add_system(
                    [
                        {"role": "user", "content": user},
                        {"role": "assistant", "content": assistant},
                    ],
                    args.system_prompt,
                ),
                "source": EMOTION_DATASET,
                "task": "emotion_recognition",
            }
        )
        if reached_limit(rows, args.max_emotion):
            break
    return maybe_limit(rows, args.max_emotion, rng)


def dedupe_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for row in rows:
        key = json.dumps(row["messages"], ensure_ascii=False, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    return deduped


def oversample_rows(rows: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    oversampled: list[dict[str, Any]] = []
    for row in rows:
        if row["source"] == ADORABLE_DATASET:
            repeat = max(args.adorable_repeat, 1)
        elif row["source"] == EMOTION_DATASET:
            repeat = max(args.emotion_repeat, 1)
        else:
            repeat = 1
        for _ in range(repeat):
            oversampled.append(row)
    return oversampled


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    output_dir = Path(args.output_dir)
    train_file = Path(args.train_file) if args.train_file else output_dir / "train.jsonl"
    eval_file = Path(args.eval_file) if args.eval_file else output_dir / "eval.jsonl"
    stats_file = Path(args.stats_file) if args.stats_file else output_dir / "stats.json"

    rows: list[dict[str, Any]] = []
    if not args.skip_finetome:
        rows.extend(build_finetome(args, rng))
    if not args.skip_adorable:
        rows.extend(build_adorable(args, rng))
    if not args.skip_emotion:
        rows.extend(build_emotion_classification(args, rng))

    rows = oversample_rows(dedupe_rows(rows), args)
    rng.shuffle(rows)
    if not rows:
        raise RuntimeError("No training rows were produced. Check dataset access and column names.")

    eval_count = max(1, int(len(rows) * args.validation_ratio))
    eval_rows = rows[:eval_count]
    train_rows = rows[eval_count:]

    write_jsonl(train_file, train_rows)
    write_jsonl(eval_file, eval_rows)

    stats = {
        "total": len(rows),
        "train": len(train_rows),
        "eval": len(eval_rows),
        "by_source": Counter(row["source"] for row in rows),
        "by_task": Counter(row["task"] for row in rows),
        "train_file": str(train_file),
        "eval_file": str(eval_file),
    }
    stats_file.parent.mkdir(parents=True, exist_ok=True)
    with stats_file.open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, ensure_ascii=False, indent=2)

    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
