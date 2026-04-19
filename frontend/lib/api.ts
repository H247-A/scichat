/**
 * Typed client for the SciChat backend API.
 *
 * Keeps all fetch calls in one file so refactoring the backend contract is
 * a single-file change. Types mirror backend/app/models.py.
 */

const API = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export type QuestionType = "specific" | "whole_paper" | "multi_section";

export interface Paper {
  id: string;
  title: string;
  source: string;
  num_chunks: number;
}

export interface Citation {
  chunk_id: string;
  paper_id: string;
  section: string | null;
  page: number | null;
  snippet: string;
}

export interface AnswerResponse {
  answer: string;
  citations: Citation[];
  question_type: QuestionType;
  latency_ms: number;
}

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${res.status}: ${text}`);
  }
  return res.json() as Promise<T>;
}

export async function ingestArxiv(urlOrId: string): Promise<Paper> {
  const res = await fetch(`${API}/papers/arxiv`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url_or_id: urlOrId }),
  });
  return json<Paper>(res);
}

export async function ingestUpload(file: File, title?: string): Promise<Paper> {
  const form = new FormData();
  form.append("file", file);
  if (title) form.append("title", title);
  const res = await fetch(`${API}/papers/upload`, {
    method: "POST",
    body: form,
  });
  return json<Paper>(res);
}

export async function listPapers(): Promise<Paper[]> {
  const res = await fetch(`${API}/papers`);
  return json<Paper[]>(res);
}

export async function ask(paperId: string, question: string): Promise<AnswerResponse> {
  const res = await fetch(`${API}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ paper_id: paperId, question }),
  });
  return json<AnswerResponse>(res);
}
