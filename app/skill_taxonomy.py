from __future__ import annotations


CANONICAL_SKILLS: dict[str, set[str]] = {
    "python": {"python", "py"},
    "fastapi": {"fastapi", "fast api"},
    "langchain": {"langchain", "lc"},
    "langgraph": {"langgraph"},
    "rag": {"rag", "retrieval augmented generation", "retrieval-augmented generation", "知识库", "检索增强"},
    "agent": {"agent", "agents", "ai agent", "智能体", "multi-agent", "multi agent"},
    "llm": {"llm", "large language model", "大模型", "glm", "qwen", "openai", "gpt"},
    "prompt engineering": {"prompt", "prompt engineering", "提示词"},
    "tool calling": {"tool calling", "function calling", "工具调用"},
    "vector database": {"vector database", "向量数据库", "faiss", "chroma", "qdrant", "milvus"},
    "sqlite": {"sqlite", "sql"},
    "docker": {"docker", "container"},
    "git": {"git", "github"},
    "streamlit": {"streamlit"},
    "gradio": {"gradio"},
    "pandas": {"pandas"},
    "numpy": {"numpy"},
    "sklearn": {"sklearn", "scikit-learn", "tf-idf", "tfidf"},
    "pytest": {"pytest", "unit test", "测试"},
    "api": {"api", "rest", "http"},
    "web scraping": {"web scraping", "crawler", "爬虫", "beautifulsoup", "bs4", "playwright"},
    "resume matching": {"resume", "ats", "jd", "job description", "简历", "岗位匹配"},
}


INTERNSHIP_KEYWORDS = {
    "intern",
    "internship",
    "实习",
    "实习生",
    "校招",
    "大模型应用",
    "ai agent",
    "agent",
    "rag",
}


def normalize_text(text: str) -> str:
    return " ".join(text.lower().replace("_", " ").replace("-", " ").split())


def extract_skills(text: str) -> list[str]:
    normalized = normalize_text(text)
    found: list[str] = []
    for canonical, aliases in CANONICAL_SKILLS.items():
        if any(alias in normalized for alias in aliases):
            found.append(canonical)
    return sorted(found)


def infer_job_requirements(text: str) -> list[str]:
    skills = extract_skills(text)
    requirements: list[str] = []
    for skill in skills:
        requirements.append(f"具备 {skill} 相关经验")
    normalized = normalize_text(text)
    if "deploy" in normalized or "部署" in normalized:
        requirements.append("能够完成服务部署或接口交付")
    if "evaluate" in normalized or "评测" in normalized or "evaluation" in normalized:
        requirements.append("理解大模型应用评测方法")
    if "team" in normalized or "协作" in normalized:
        requirements.append("具备工程协作和文档表达能力")
    return requirements

