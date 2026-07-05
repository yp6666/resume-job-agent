# AI Intern Job Search and Resume Match Agent

一个适合写进简历的 Python Agent 项目：输入简历和 AI/Python 实习岗位 JD，系统会解析岗位要求、检索简历证据、计算匹配分数、生成缺失技能建议、面试题和定制化自我介绍。

本项目参考了已克隆的上游仓库 `assafelovic/gpt-researcher` 的“研究 Agent + 证据汇总 + 报告生成”思路，并改造成垂直的求职场景。详见 [UPSTREAM.md](UPSTREAM.md)。

## Tech Stack

- Python
- FastAPI: `/search`, `/match`, `/match-url`, `/upload-resume`, `/agent/chat`, `/agent/search-zhilian`, `/agent/apply-zhilian`, `/reports`
- LangGraph: 编排“简历解析 -> 偏好收集 -> 智联搜索 -> 投递计划”的 Agent 工作流
- Playwright: 智联招聘页面自动化适配器，默认 dry-run
- 静态前端页面：FastAPI 根路径直接访问
- Streamlit: 备用可视化界面
- LLM 配置台：支持 DeepSeek、OpenAI-compatible、Ollama，本地动态识别模型
- RAG: 本地 TF-IDF 检索简历项目证据
- SQLite: 本地开发兜底保存匹配报告历史
- PostgreSQL + Redis + pgvector + S3/MinIO: 生产级会话、热状态、语义记忆和对象存储
- BeautifulSoup/Requests: 可选岗位 URL 采集
- pytest: 核心逻辑与 API 测试

## Features

- 简历解析：抽取技能、项目、教育和经历
- 岗位搜索：基于本地岗位库和简历画像检索匹配岗位
- 岗位解析：抽取 title/company/location 和技能要求
- RAG 证据检索：从简历和项目经历中检索支撑片段
- 可解释评分：输出 matched skills、missing skills、score 和 verdict
- 简历优化建议：针对缺失技能给出补强建议
- 面试准备：生成岗位相关问题
- 定制自我介绍：面向具体 JD 生成 pitch
- DeepSeek 增强：配置 API Key 后可调用 `deepseek-chat` 优化建议、面试题和自我介绍
- 历史记录：SQLite 持久化报告
- LangGraph 求职 Agent：通过对话收集城市、薪资、实习/全职、远程和岗位关键词
- PDF 简历上传：用 `pypdf` 提取文本并更新 Agent session
- 智联招聘工具：按城市、薪资和关键词生成搜索；dry-run 不返回虚构岗位，真实结果只能来自 Playwright 搜索
- 投递保护：投递前必须指定岗位 ID 并显式确认；默认 dry-run 不会点击投递按钮

## Production Storage Architecture

当前 Agent 存储层按生产架构拆分：

- PostgreSQL：持久化每个独立会话、完整消息历史、全局 LLM 配置和对象引用
- Redis：缓存当前会话热状态，加速刷新和多轮恢复
- pgvector：保存语义记忆表 `semantic_memories`，后续可接 embedding 做长期记忆检索
- S3/MinIO：保存上传简历、附件和大日志，数据库只保存对象引用
- 知识图谱：预留为复杂长期记忆层，适合后续接 Neo4j 或 AGE

核心实现：

```text
app/runtime_store.py
```

主要表：

```text
agent_sessions       会话元数据和完整 LangGraph state
agent_messages       每轮 user/assistant/tool 消息历史
global_llm_config    所有会话共用的一份 LLM 配置
semantic_memories    pgvector 语义记忆
object_refs          简历、附件、大日志对象引用
```

没有配置外部服务时，项目会自动使用本地开发兜底；配置 `DATABASE_URL`、`REDIS_URL`、`S3_*` 后启用生产存储。

## LangGraph + 智联实现说明

本项目参考了 `loks666/get_jobs` 的平台适配器思路。该项目使用 Java + Playwright 操作智联页面，本项目改成 Python 工具并注册到 LangGraph 节点：

- `app/prompts.py`: Agent system prompt，约束“先补齐求职偏好、不得虚构岗位、投递前必须确认”
- `app/zhilian_tools.py`: 智联工具层，包含 `search_zhilian_jobs`、`apply_zhilian_job`、PDF 简历解析和偏好抽取
- `app/agent_graph.py`: LangGraph 状态图，节点包括 `collect_preferences`、`search_zhilian`、`prepare_applications`、`reply`
- `app/api.py`: 暴露 Agent API，前端通过 session 调用

智联搜索的核心选择器来自参考项目：

```text
搜索页：https://www.zhaopin.com/sou/jl{cityCode}/p1?sl={salaryCode}
职位卡片：div.joblist-box__item
职位标题：a.jobinfo__name
薪资：p.jobinfo__salary
公司：div.companyinfo__name
投递按钮：button.collect-and-apply__btn
```

真实平台自动化需要注意：

- 智联可能要求微信扫码、验证码、默认简历选择，这些步骤必须由用户手动完成。
- 页面结构可能变化，所以工具保留了多个搜索框 selector fallback。
- 为避免误投，API 默认 `dry_run=true`；即使关闭 dry-run，也必须传 `confirm_apply=true` 和明确的 `job_ids`。
- 当前测试覆盖的是 dry-run 和投递保护逻辑；真实浏览器投递需要本机安装 Playwright 浏览器并用人工登录态验证。

## Quick Start

```bash
cd ai-intern-job-agent
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m playwright install chromium
```

启动生产依赖：

```bash
docker compose up -d postgres redis minio
cp .env.example .env
```

加载环境变量后运行 FastAPI：

```bash
set -a
source .env
set +a
uvicorn app.api:app --reload
```

运行 CLI：

```bash
python -m app.cli \
  --resume data/resumes/sample_resume.md \
  --job data/sample_jobs/ai_agent_intern.md \
  --name Pengpeng
```

运行 FastAPI：

```bash
uvicorn app.api:app --reload
```

打开前端页面和接口文档：

```text
http://127.0.0.1:8000
http://127.0.0.1:8000/docs
```

前端的 LLM 配置台默认选择 DeepSeek：

```text
Provider: DeepSeek
Base URL: https://api.deepseek.com
Model: deepseek-chat
```

填入 API Key 后点击“识别模型”，如果服务可访问，会从 `/models` 动态读取模型列表。未配置可用 LLM 或调用失败时，系统停止生成并提示检查配置，不使用内置回复兜底。

运行 Streamlit：

```bash
streamlit run streamlit_app.py
```

运行测试：

```bash
pytest -q
```

## Resume Bullet Example

```text
AI 实习岗位搜索与简历匹配 Agent | Python, FastAPI, RAG, SQLite, Streamlit

- 基于 Python + LangGraph 构建求职 Agent，支持 PDF 简历解析、多轮偏好收集、智联岗位搜索和投递计划生成
- 使用 FastAPI 封装 /agent/chat、/agent/search-zhilian、/agent/apply-zhilian，并通过 dry-run 和确认机制避免误投
- 接入 DeepSeek/OpenAI-compatible LLM 配置台，未配置 API Key 时自动回退本地 RAG 与规则评分
- 参考 Playwright 平台适配器实现智联 selector 工具，并用 pytest 覆盖偏好抽取、岗位搜索、投递保护和 API 流程
```
