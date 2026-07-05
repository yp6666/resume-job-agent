# Resume Job Agent

一个基于简历驱动的智能求职 Agent。用户上传简历后，系统通过对话了解城市、薪资、实习/全职等偏好，自动判断求职方向，并在招聘平台筛选岗位、记录投递进度。

> 当前招聘平台适配：智联招聘。真实投递需要用户自行登录并确认平台页面状态。

## Features

- PDF 简历解析：提取文本、技能和项目经历
- 多轮对话：根据简历和用户偏好判断求职方向
- LLM 配置台：支持 DeepSeek、OpenAI-compatible、Ollama 等
- LangGraph 工作流：偏好收集、岗位筛选、自动投递状态管理
- 智联招聘自动化：Playwright 搜索、筛选、投递、去重
- 会话持久化：每个会话独立保存简历、对话、投递记录
- 投递节奏控制：支持每批数量、总上限、批次休息时间
- 前端工作台：对话、上传简历、登录状态、投递统计、LLM 配置

## Tech Stack

- Python 3.11+
- FastAPI
- LangGraph
- Playwright
- PostgreSQL / Redis / pgvector / S3 or MinIO
- Vanilla HTML / CSS / JavaScript
- pytest

## Quick Start

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m playwright install chromium
```

启动本地依赖：

```bash
docker compose up -d postgres redis minio
cp .env.example .env
```

启动服务：

```bash
set -a
source .env
set +a
uvicorn app.api:app --reload
```

访问：

```text
http://127.0.0.1:8000
http://127.0.0.1:8000/docs
```

运行测试：

```bash
pytest -q
```

## LLM Config

前端左侧进入 LLM 配置页，填写供应商、Base URL、模型名和 API Key。

DeepSeek 示例：

```text
Provider: DeepSeek
Base URL: https://api.deepseek.com
Model: deepseek-chat
```

API Key 只保存在当前浏览器会话中，不会写入仓库。

## Safety Notes

- 不要提交 `.env`、数据库、浏览器 cookie、简历文件和运行日志
- `.gitignore` 已默认忽略 `data/browser/`、`data/runtime/`、`data/objects/`、`*.db`、`.venv/`
- 智联页面可能触发扫码、验证码或真人验证，需要用户手动完成
- 自动投递前请确认投递参数，避免过度投递

## Project Structure

```text
app/
  api.py              FastAPI API
  agent_graph.py      LangGraph 工作流
  zhilian_tools.py    智联招聘 Playwright 工具
  runtime_store.py    会话、对象和存储层
  prompts.py          Agent Prompt
frontend/
  index.html          主工作台
  app.js              前端交互
  settings.html       LLM 配置页
tests/                单元测试与 API 测试
```

## Resume Bullet

```text
智能求职 Agent | Python, FastAPI, LangGraph, Playwright, PostgreSQL, Redis

- 构建简历驱动的求职 Agent，支持 PDF 简历解析、多轮偏好收集、岗位筛选与自动投递
- 使用 LangGraph 编排求职工作流，结合 FastAPI 提供会话、LLM 配置、招聘平台工具等接口
- 基于 Playwright 实现智联招聘搜索、筛选、投递和去重，并支持批量投递节奏控制
- 设计 PostgreSQL + Redis + pgvector + 对象存储架构，支持会话历史、热状态和文件持久化
```
