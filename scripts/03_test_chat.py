from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from emotion_dialogue_utils import (
    DEFAULT_SYSTEM_PROMPT,
    DEFAULT_ADAPTER_DIR,
    DEFAULT_MODEL_NAME,
    ensure_system_message,
    generate_chat_reply,
    load_chat_model,
    str2bool,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive chat test for Qwen3 emotion LoRA.")
    parser.add_argument("--model-name-or-path", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--adapter-path", default=DEFAULT_ADAPTER_DIR)
    parser.add_argument("--no-adapter", action="store_true")
    parser.add_argument("--load-in-4bit", type=str2bool, default=True)
    parser.add_argument("--torch-dtype", default="auto")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--enable-thinking", type=str2bool, default=False)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    adapter_path = None if args.no_adapter else args.adapter_path
    model, tokenizer = load_chat_model(
        args.model_name_or_path,
        adapter_path=adapter_path,
        load_in_4bit=args.load_in_4bit,
        torch_dtype=args.torch_dtype,
        device_map=args.device_map,
    )

    history = []
    print("情感对话模型已启动。输入 exit / quit 结束。")
    while True:
        user_text = input("\n你：").strip()
        if user_text.lower() in {"exit", "quit", "q"}:
            break
        if not user_text:
            continue

        messages = ensure_system_message(history + [{"role": "user", "content": user_text}], args.system_prompt)
        result = generate_chat_reply(
            model,
            tokenizer,
            messages,
            enable_thinking=args.enable_thinking,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
        )
        print(f"助手：{result.content}")
        if result.thinking:
            print(f"[thinking] {result.thinking}")
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": result.content})


if __name__ == "__main__":
    main()
