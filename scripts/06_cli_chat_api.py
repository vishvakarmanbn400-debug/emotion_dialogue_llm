from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from robot_integration.emotion_llm_client import EmotionLLMClient


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chat with the local emotion LLM API from command line.")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = EmotionLLMClient(args.url)
    history: list[dict[str, str]] = []

    if args.prompt:
        reply = client.chat(
            args.prompt,
            history=history,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        print(reply)
        return

    print("本地情感对话模型命令行已启动。输入 exit / quit / q 退出。")
    while True:
        text = input("\n你：").strip()
        if text.lower() in {"exit", "quit", "q"}:
            break
        if not text:
            continue
        reply = client.chat(
            text,
            history=history,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        print(f"助手：{reply}")
        history.append({"role": "user", "content": text})
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
