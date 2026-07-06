from __future__ import annotations

from dataclasses import dataclass
import json
import socket
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .models import JobPosting, MatchReport, ResumeProfile


PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "offline": {
        "label": "Offline rules + local RAG",
        "base_url": "",
        "default_model": "",
    },
    "deepseek": {
        "label": "DeepSeek",
        "base_url": "https://api.deepseek.com",
        "default_model": "deepseek-chat",
    },
    "openai": {
        "label": "OpenAI",
        "base_url": "https://api.openai.com/v1",
        "default_model": "gpt-5-mini",
    },
    "gemini": {
        "label": "Google Gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "default_model": "gemini-3.5-flash",
    },
    "qwen": {
        "label": "Alibaba Qwen",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "default_model": "qwen-plus",
    },
    "zhipu": {
        "label": "Zhipu GLM",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "default_model": "glm-4-flash",
    },
    "moonshot": {
        "label": "Moonshot Kimi",
        "base_url": "https://api.moonshot.cn/v1",
        "default_model": "kimi-k2.5",
    },
    "siliconflow": {
        "label": "SiliconFlow",
        "base_url": "https://api.siliconflow.cn/v1",
        "default_model": "deepseek-ai/DeepSeek-V3.2",
    },
    "openrouter": {
        "label": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "openrouter/auto",
    },
    "volcengine": {
        "label": "Volcengine Ark",
        "base_url": "https://ark.cn-beijing.volces.com/api/v3",
        "default_model": "doubao-seed-1-6-flash-250828",
    },
    "ollama": {
        "label": "Ollama Local",
        "base_url": "http://127.0.0.1:11434/v1",
        "default_model": "qwen2.5:7b",
    },
    "openai-compatible": {
        "label": "Custom OpenAI-compatible",
        "base_url": "",
        "default_model": "",
    },
}


@dataclass
class LLMConfig:
    provider: str = "offline"
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    enabled: bool = False
    timeout: int = 45

    @classmethod
    def from_mapping(cls, data: dict[str, Any] | None) -> "LLMConfig":
        if not data:
            return cls()
        provider = str(data.get("provider") or "offline")
        preset = PROVIDER_PRESETS.get(provider, {})
        return cls(
            provider=provider,
            base_url=str(data.get("base_url") or preset.get("base_url") or "").rstrip("/"),
            api_key=str(data.get("api_key") or ""),
            model=str(data.get("model") or preset.get("default_model") or ""),
            enabled=bool(data.get("enabled", provider != "offline")),
            timeout=max(5, min(180, int(data.get("timeout") or 45))),
        )

    def redacted(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "base_url": self.base_url,
            "model": self.model,
            "enabled": self.enabled,
            "api_key_set": bool(self.api_key),
        }

    def usable(self) -> bool:
        return self.enabled and bool(self.base_url and self.model) and (
            self.provider == "ollama" or bool(self.api_key)
        )


class OpenAICompatibleLLM:
    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    def list_models(self) -> list[str]:
        if not self.config.base_url:
            return []
        response = self._request("GET", "/models")
        data = response.get("data", [])
        models = [str(item.get("id")) for item in data if item.get("id")]
        if not models and isinstance(data, list):
            models = [str(item) for item in data]
        return sorted(models)

    def chat(self, messages: list[dict[str, str]], system_prompt: str = "") -> str:
        if not self.config.usable():
            raise LLMError("LLM configuration is incomplete")
        request_messages = []
        if system_prompt:
            request_messages.append({"role": "system", "content": system_prompt})
        request_messages.extend(messages)
        response = self._request(
            "POST",
            "/chat/completions",
            {
                "model": self.config.model,
                "messages": request_messages,
                "temperature": 0.2,
            },
        )
        content = response.get("choices", [{}])[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            content = "".join(str(item.get("text", "")) for item in content if isinstance(item, dict))
        text = str(content or "").strip()
        if not text:
            raise LLMError("LLM returned an empty response")
        return text

    def enhance_report(
        self,
        resume: ResumeProfile,
        job: JobPosting,
        report: MatchReport,
    ) -> MatchReport:
        if not self.config.usable():
            return report
        prompt = build_enhancement_prompt(resume, job, report)
        payload = {
            "model": self.config.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "你是一个严谨的中文 AI 实习求职教练。"
                        "只基于给定简历、岗位和规则匹配结果增强表达，不要编造经历。"
                        "必须返回 JSON，字段为 suggestions、interview_questions、tailored_pitch。"
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        }
        response = self._request("POST", "/chat/completions", payload)
        content = (
            response.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )
        enhanced = json.loads(content)
        report.suggestions = _string_list(enhanced.get("suggestions")) or report.suggestions
        report.interview_questions = (
            _string_list(enhanced.get("interview_questions")) or report.interview_questions
        )
        pitch = str(enhanced.get("tailored_pitch") or "").strip()
        if pitch:
            report.tailored_pitch = pitch
        report.sources.append(
            {
                "id": "llm-enhancement",
                "text": f"Enhanced by {self.config.provider}/{self.config.model}",
                "score": 1.0,
                "metadata": self.config.redacted(),
            }
        )
        return report

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.config.base_url}{path}"
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        request = Request(url, data=body, headers=headers, method=method)
        raw = ""
        for attempt in range(2):
            try:
                with urlopen(request, timeout=self.config.timeout) as response:
                    raw = response.read().decode("utf-8")
                break
            except HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="ignore")
                raise LLMError(f"LLM HTTP {exc.code}: {detail}") from exc
            except URLError as exc:
                if _is_timeout_error(exc) and attempt == 0:
                    continue
                if _is_timeout_error(exc):
                    raise LLMTimeoutError(f"模型请求在 {self.config.timeout} 秒后超时，请重试。") from exc
                raise LLMError(f"LLM connection failed: {exc.reason}") from exc
            except (TimeoutError, socket.timeout) as exc:
                if attempt == 0:
                    continue
                raise LLMTimeoutError(f"模型请求在 {self.config.timeout} 秒后超时，请重试。") from exc
        return json.loads(raw or "{}")


class LLMError(RuntimeError):
    pass


class LLMTimeoutError(LLMError):
    pass


def _is_timeout_error(exc: URLError) -> bool:
    reason = getattr(exc, "reason", None)
    return isinstance(reason, (TimeoutError, socket.timeout)) or "timed out" in str(reason).lower()


def identify_provider(base_url: str, model: str = "") -> str:
    target = f"{base_url} {model}".lower()
    if "deepseek" in target:
        return "deepseek"
    if "generativelanguage.googleapis.com" in target or "gemini" in target:
        return "gemini"
    if "dashscope" in target or "qwen" in target:
        return "qwen"
    if "bigmodel.cn" in target or "glm-" in target:
        return "zhipu"
    if "moonshot" in target or "kimi" in target:
        return "moonshot"
    if "siliconflow" in target:
        return "siliconflow"
    if "openrouter" in target:
        return "openrouter"
    if "volces.com" in target or "doubao" in target:
        return "volcengine"
    if "ollama" in target or "11434" in target:
        return "ollama"
    if "api.openai.com" in target or target.strip().startswith("openai"):
        return "openai"
    if "/v1" in target:
        return "openai-compatible"
    return "openai-compatible" if base_url else "offline"


def provider_options() -> list[dict[str, str]]:
    return [
        {"id": key, **value}
        for key, value in PROVIDER_PRESETS.items()
        if key != "offline"
    ]


def build_enhancement_prompt(resume: ResumeProfile, job: JobPosting, report: MatchReport) -> str:
    return json.dumps(
        {
            "candidate": resume.name,
            "resume_skills": resume.skills,
            "resume_projects": resume.projects,
            "job": {
                "title": job.title,
                "company": job.company,
                "location": job.location,
                "description": job.description[:3000],
            },
            "rule_report": {
                "score": report.score,
                "matched_skills": report.matched_skills,
                "missing_skills": report.missing_skills,
                "evidence": report.resume_evidence,
            },
            "output_requirements": {
                "suggestions": "4-6 条，具体到简历项目怎么改",
                "interview_questions": "6-8 条，贴合岗位和缺失技能",
                "tailored_pitch": "一段 80-120 字中文自我介绍",
            },
        },
        ensure_ascii=False,
    )


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item).strip() for item in value if str(item).strip()]
