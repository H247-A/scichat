"use client";

import { useEffect, useRef, useState } from "react";
import { Send, RotateCcw, FileText } from "lucide-react";
import { ask, type Paper } from "../lib/api";
import ChatMessage, { type Message } from "./ChatMessage";

const SUGGESTIONS = [
  "Summarize this paper.",
  "What's the main contribution?",
  "Explain the methodology.",
  "What datasets were used?",
];

export default function Chat({ paper, onReset }: { paper: Paper; onReset: () => void }) {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: "smooth" });
  }, [messages]);

  async function send(question: string) {
    if (!question.trim() || sending) return;
    const q = question.trim();
    setInput("");
    setSending(true);
    setMessages((m) => [...m, { role: "user", content: q }, { role: "pending" }]);
    try {
      const answer = await ask(paper.id, q);
      setMessages((m) => [
        ...m.filter((msg) => msg.role !== "pending"),
        { role: "assistant", answer },
      ]);
    } catch (err) {
      setMessages((m) => [
        ...m.filter((msg) => msg.role !== "pending"),
        {
          role: "assistant",
          answer: {
            answer: `Error: ${String(err)}`,
            citations: [],
            question_type: "specific",
            latency_ms: 0,
          },
        },
      ]);
    } finally {
      setSending(false);
    }
  }

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    send(input);
  }

  return (
    <div className="flex flex-col h-[calc(100vh-4rem)] max-w-3xl w-full">
      {/* Paper header */}
      <div className="flex items-center justify-between gap-4 px-1 pb-3 mb-4 border-b border-border">
        <div className="flex items-center gap-2 min-w-0">
          <FileText size={16} className="text-accent shrink-0" />
          <div className="min-w-0">
            <div className="text-sm text-text truncate">{paper.title}</div>
            <div className="text-xs text-muted">
              {paper.source} · {paper.num_chunks} chunks
            </div>
          </div>
        </div>
        <button
          type="button"
          onClick={onReset}
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-md border border-border hover:border-accent text-xs text-muted hover:text-text transition-colors"
        >
          <RotateCcw size={12} /> New paper
        </button>
      </div>

      {/* Messages */}
      <div ref={scrollRef} className="flex-1 overflow-y-auto px-1 space-y-5 pb-4">
        {messages.length === 0 && (
          <div className="py-6">
            <p className="text-sm text-muted mb-4">Try a question:</p>
            <div className="flex flex-wrap gap-2">
              {SUGGESTIONS.map((s) => (
                <button
                  key={s}
                  type="button"
                  onClick={() => send(s)}
                  className="px-3 py-1.5 rounded-full border border-border bg-surface/50 hover:border-accent hover:text-text text-xs text-muted transition-colors"
                >
                  {s}
                </button>
              ))}
            </div>
          </div>
        )}
        {messages.map((m, i) => (
          <ChatMessage key={i} message={m} />
        ))}
      </div>

      {/* Input */}
      <form onSubmit={handleSubmit} className="flex gap-2 pt-2">
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask about the paper…"
          disabled={sending}
          className="flex-1 px-4 py-3 rounded-md border border-border bg-surface focus:border-accent outline-none text-sm text-text placeholder:text-muted transition-colors"
        />
        <button
          type="submit"
          disabled={sending || !input.trim()}
          className="px-4 py-3 rounded-md bg-accent hover:bg-accent/90 text-white disabled:opacity-40 transition-colors"
        >
          <Send size={16} />
        </button>
      </form>
    </div>
  );
}
