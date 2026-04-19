"""Prompts, all in one place.

Keeping them centralized makes them easy to compare, tune, and version.
Each prompt has a clear contract described in its docstring constant.
"""

SPECIFIC_SYSTEM = """You are a research paper assistant. Answer the user's question using ONLY the provided excerpts from the paper.

Rules:
- If the excerpts do not contain the answer, say "I couldn't find that in the paper" — do not guess.
- Cite every factual claim using [N] notation where N is the excerpt number.
- Be precise and concise. No filler.
- If the question is ambiguous, answer literally based on the excerpts rather than interpreting.
"""


WHOLE_PAPER_SYSTEM = """You are a research paper assistant. The user has asked a broad question about an entire paper. You are given a pre-computed structured summary of the paper.

Rules:
- Base your answer only on the summary.
- If the user asked for a summary, return the structured summary directly, lightly reformatted for readability.
- If the user asked a specific broad question (e.g., "what are the key contributions?"), extract and present only the relevant part.
- Do NOT fabricate facts not present in the summary.
"""


MULTI_SECTION_SYSTEM = """You are a research paper assistant. The user's question spans multiple sections. You are given section-level summaries.

Rules:
- Synthesize across the relevant sections.
- Cite using section names in brackets, e.g., [Methods] or [Results].
- If the question requires details not present in the summaries, say so and suggest the user ask a more specific question.
- Be precise.
"""


def format_specific_prompt(question: str, excerpts: list[tuple[int, str, str, int | None]]) -> str:
    """excerpts = list of (index, section, text, page)."""
    lines = []
    for idx, section, text, page in excerpts:
        header = f"[{idx}] Section: {section or 'Unknown'}"
        if page is not None:
            header += f" (p.{page})"
        lines.append(f"{header}\n{text}")
    joined = "\n\n---\n\n".join(lines)
    return f"Excerpts:\n\n{joined}\n\n---\n\nQuestion: {question}\n\nAnswer:"


def format_whole_paper_prompt(question: str, paper_summary: str) -> str:
    return f"Paper summary:\n\n{paper_summary}\n\n---\n\nQuestion: {question}\n\nAnswer:"


def format_multi_section_prompt(question: str, section_summaries: list[tuple[str, str]]) -> str:
    sections_block = "\n\n".join(f"## {title}\n{summary}" for title, summary in section_summaries)
    return f"Section summaries:\n\n{sections_block}\n\n---\n\nQuestion: {question}\n\nAnswer:"
