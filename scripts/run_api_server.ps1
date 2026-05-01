$ErrorActionPreference = "Stop"

$env:HF_HOME = if ($env:HF_HOME) { $env:HF_HOME } else { "D:\hf_cache" }
$env:MODEL_PATH = if ($env:MODEL_PATH) { $env:MODEL_PATH } else { "Qwen/Qwen3-4B" }
$env:ADAPTER_PATH = if ($env:ADAPTER_PATH) { $env:ADAPTER_PATH } else { "outputs/qwen3-4b-emotion-lora" }
$env:LOAD_IN_4BIT = if ($env:LOAD_IN_4BIT) { $env:LOAD_IN_4BIT } else { "true" }
$env:ENABLE_THINKING = if ($env:ENABLE_THINKING) { $env:ENABLE_THINKING } else { "false" }
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

.\.venv\Scripts\python.exe -m uvicorn app:app --host 0.0.0.0 --port 8000
