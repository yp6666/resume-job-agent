from __future__ import annotations

from dataclasses import asdict

import streamlit as st

from app.agent import InternshipMatchAgent
from app.parsers import parse_job_text, parse_resume
from app.search import LocalJobSearchAgent
from app.storage import MatchStore


st.set_page_config(page_title="AI 实习岗位匹配 Agent", layout="wide")
st.title("AI 实习岗位搜索与简历匹配 Agent")

resume_text = st.text_area("简历文本", height=260, placeholder="粘贴你的 Markdown / TXT 简历")
job_text = st.text_area("岗位 JD", height=260, placeholder="粘贴 AI Agent / Python 实习岗位 JD")
candidate_name = st.text_input("姓名", value="Candidate")

if st.button("先搜索本地岗位库"):
    if not resume_text.strip():
        st.warning("请先填写简历。")
    else:
        resume = parse_resume(resume_text, candidate_name)
        results = LocalJobSearchAgent("data/sample_jobs").search(resume, top_k=5)
        st.subheader("岗位搜索结果")
        st.dataframe(results, use_container_width=True)

if st.button("开始匹配", type="primary"):
    if not resume_text.strip() or not job_text.strip():
        st.warning("请先填写简历和岗位 JD。")
    else:
        report = InternshipMatchAgent(MatchStore()).analyze(
            parse_resume(resume_text, candidate_name),
            parse_job_text(job_text),
        )
        data = asdict(report)
        st.metric("匹配分数", data["score"])
        st.write(data["verdict"])
        col1, col2 = st.columns(2)
        col1.subheader("匹配技能")
        col1.write(data["matched_skills"])
        col2.subheader("缺失技能")
        col2.write(data["missing_skills"])
        st.subheader("简历优化建议")
        st.write(data["suggestions"])
        st.subheader("面试问题")
        st.write(data["interview_questions"])
        st.subheader("定制自我介绍")
        st.write(data["tailored_pitch"])
