@echo off
REM 本地模型环境（Ollama 跑在本机 11434）
REM 用法：在 cmd 里先执行  env_local.cmd  再跑 python 脚本
REM 注意：set 只对当前窗口生效；双击运行会在结束后关闭，没用

set OLLAMA_MODELS=~/ollama/models

REM ---- 抽取器用的对话模型 ----
set MEMORY_LLM_BASE=http://127.0.0.1:11434/v1
set MEMORY_LLM_KEY=ollama
set MEMORY_LLM_MODEL=qwen2.5:7b

REM ---- 向量模型（Ollama 的 /v1/embeddings 是 OpenAI 兼容的）----
set EMBED_API_BASE=http://127.0.0.1:11434/v1
set EMBED_API_KEY=ollama
set EMBED_MODEL=bge-m3

echo [env] 本地模型环境已设置：%MEMORY_LLM_MODEL% + %EMBED_MODEL%
