"use client";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import CitationList from "./CitationList";
import type { AnswerResponse, QuestionType } from "../lib/api";

export type UserMessage = { role: "user"; content: string };
export type AssistantMessage = { role: "assistant"; answer: AnswerResponse };
export type PendingMessage = { role: "pending" };
export type Message = UserMessage | AssistantMessage | PendingMessage;

const ROUTE_LABELS: Record<QuestionType, string> = {
  specific: "Hybrid retrieval + rerank",
  whole_paper: "Paper summary",
  multi_section: "Section summaries",
};

const ROUTE_COLORS: Record<QuestionType, string> = {
  specific: "bg-emerald-900/40 text-emerald-300 border-emerald-800",
  whole_paper: "bg-violet-900/40 text-violet-300 border-violet-800",
  multi_section: "bg-amber-900/40 text-amber-300 border-amber-800",
};

export default function ChatMessage({ message }: { message: Message }) {
  if (message.role === "user") {
    return (
      <div className="flex justify-end">
        <div className="max-w-[80%] px-4 py-2.5 rounded-2xl rounded-br-sm bg-accent text-white text-sm">
          {message.content}
        </div>
      </div>
    );
  }

  if (message.role === "pending") {
    return (
      <div className="flex items-center gap-1 px-4 py-3 text-muted">
        <span className="typing-dot" />
        <span className="typing-dot" />
        <span className="typing-dot" />
      </div>
    );
  }

  const { answer, citations, question_type, latency_ms } = message.answer;
  return (
    <div className="max-w-[90%]">
      <div className="flex items-center gap-2 mb-2 text-xs">
        <span
          className={`px-2 py-0.5 rounded-full border ${ROUTE_COLORS[question_type]}`}
        >
          {ROUTE_LABELS[question_type]}
        </span>
        <span className="text-muted">{(latency_ms / 1000).toFixed(2)}s</span>
      </div>
      <div className="markdown text-sm text-text">
        <ReactMarkdown remarkPlugins={[remarkGfm]}>{answer}</ReactMarkdown>
      </div>
      <CitationList citations={citations} />
    </div>
  );
}
