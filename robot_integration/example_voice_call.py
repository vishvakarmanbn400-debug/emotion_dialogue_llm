from __future__ import annotations

from emotion_llm_client import EmotionLLMClient


def main() -> None:
    client = EmotionLLMClient("http://127.0.0.1:8000")
    history: list[dict[str, str]] = []
    while True:
        text = input("ASR识别文本> ").strip()
        if text.lower() in {"q", "quit", "exit"}:
            break
        reply = client.chat(text, history=history)
        print("发给TTS朗读>", reply)
        history.append({"role": "user", "content": text})
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
