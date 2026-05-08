"""Run a curated set of canonical course questions through the tutor.

Writes demo.md showing each question, the retrieved sources, and the tutor's
response in two modes (direct and Socratic). For one error-handling example,
also runs explain_error mode.

This is the artifact to attach to the seed grant application.
"""

from __future__ import annotations

import time
from pathlib import Path

from tutor import Tutor

# Conservative spacing between LLM calls. Empirically the NYU dev tenant caps
# embeddings near 10 RPM and chat similarly; 4 seconds keeps us under that with
# margin. The retry logic in tutor.py handles anything that slips through.
INTER_CALL_SLEEP = 4.0

DEMO_QUESTIONS = [
    {
        "topic": "Vectors",
        "question": "How do I create a sequence of even numbers from 2 to 20 in R?",
    },
    {
        "topic": "Subsetting",
        "question": "What does x[x > 5] do, and how is it different from x[5]?",
    },
    {
        "topic": "Data structures",
        "question": "When should I use a list versus a data frame?",
    },
    {
        "topic": "Data import",
        "question": "How do I import a CSV file in R, and how do I make sure the first column is parsed as a date?",
    },
    {
        "topic": "Visualization",
        "question": "How do I make a scatterplot of age vs weight colored by sex using ggplot2?",
    },
    {
        "topic": "Data manipulation",
        "question": "What is the difference between filter() and select() in dplyr?",
    },
    {
        "topic": "Iteration",
        "question": "Why might a for loop be slow in R, and what is a faster alternative?",
    },
    {
        "topic": "Functions",
        "question": "How do I write a function that returns multiple values?",
    },
    {
        "topic": "Simulation",
        "question": "How do I simulate 1000 samples from a Normal(5, 2) distribution and plot a histogram?",
    },
]

ERROR_EXAMPLE = {
    "question": "I'm getting an error and I don't understand why.",
    "code": 'mean(weight)\n',
    "error": "Error in mean(weight) : object 'weight' not found",
}


def render_sources(sources: list[dict]) -> str:
    if not sources:
        return "_(no sources)_"
    lines = []
    for s in sources:
        lines.append(
            f"- {s['tag']}  ({s['source_file']}, score {s['score']})"
        )
    return "\n".join(lines)


def run_question(tutor: Tutor, item: dict, modes: list[str]) -> str:
    block = [f"### {item['topic']}: {item['question']}\n"]
    for mode in modes:
        result = tutor.ask(item["question"], mode=mode)
        block.append(f"**Mode: `{mode}`**\n")
        block.append("Retrieved sources:\n")
        block.append(render_sources(result["sources"]))
        block.append("\n\nResponse:\n")
        block.append("> " + result["answer"].replace("\n", "\n> "))
        block.append("\n\n---\n")
        time.sleep(INTER_CALL_SLEEP)
    return "\n".join(block)


def main() -> None:
    tutor = Tutor()
    out_lines = [
        "# R02Pro Tutor — Demo",
        "",
        "Canonical course questions answered by the proof-of-concept R02Pro Tutor, "
        "grounded in *R Programming: Zero to Pro* and routed through the NYU Portkey AI Gateway "
        "(`text-embedding-3-small` for retrieval, `gpt-4o` for generation).",
        "",
        "Each question is shown twice: once in `direct` mode (a normal grounded answer) "
        "and once in `socratic` mode (a hint plus a question, no full solution). One error-"
        "explanation example is included at the end.",
        "",
        "---",
        "",
    ]

    for item in DEMO_QUESTIONS:
        print(f"running: {item['question']}")
        out_lines.append(run_question(tutor, item, modes=["direct", "socratic"]))

    # Error example.
    print("running: error explanation example")
    err_block = [
        f"### Error explanation: `{ERROR_EXAMPLE['code'].strip()}` produces "
        f"`{ERROR_EXAMPLE['error']}`\n",
        "**Mode: `explain_error`**\n",
    ]
    result = tutor.ask(
        ERROR_EXAMPLE["question"],
        mode="explain_error",
        code=ERROR_EXAMPLE["code"],
        error=ERROR_EXAMPLE["error"],
    )
    err_block.append("Retrieved sources:\n")
    err_block.append(render_sources(result["sources"]))
    err_block.append("\n\nResponse:\n")
    err_block.append("> " + result["answer"].replace("\n", "\n> "))
    err_block.append("\n\n---\n")
    out_lines.append("\n".join(err_block))

    out_path = Path("demo.md")
    out_path.write_text("\n".join(out_lines), encoding="utf-8")
    print(f"\nWrote {out_path.resolve()}")


if __name__ == "__main__":
    main()
