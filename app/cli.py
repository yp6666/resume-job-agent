from __future__ import annotations

import argparse
from dataclasses import asdict
import json

from .agent import InternshipMatchAgent
from .parsers import parse_job_text, parse_resume, read_text_file
from .storage import MatchStore


def main() -> None:
    parser = argparse.ArgumentParser(description="AI intern job resume matching agent")
    parser.add_argument("--resume", required=True, help="Path to resume markdown/txt")
    parser.add_argument("--job", required=True, help="Path to job description markdown/txt")
    parser.add_argument("--name", default="Candidate")
    parser.add_argument("--db", default="data/matches.db")
    args = parser.parse_args()

    resume = parse_resume(read_text_file(args.resume), args.name)
    job = parse_job_text(read_text_file(args.job))
    report = InternshipMatchAgent(MatchStore(args.db)).analyze(resume, job)
    print(json.dumps(asdict(report), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

