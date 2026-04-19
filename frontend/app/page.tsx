"use client";

import { useState } from "react";
import PaperPicker from "../components/PaperPicker";
import Chat from "../components/Chat";
import type { Paper } from "../lib/api";

export default function Home() {
  const [paper, setPaper] = useState<Paper | null>(null);

  return (
    <main className="min-h-screen flex flex-col items-center px-4 py-8">
      <header className="w-full max-w-3xl flex items-center justify-between mb-8">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">
            sci<span className="text-accent">chat</span>
          </h1>
          <p className="text-xs text-muted mt-0.5">
            Retrieval-augmented research paper assistant
          </p>
        </div>
        <a
          href="https://github.com"
          target="_blank"
          rel="noopener noreferrer"
          className="text-xs text-muted hover:text-text transition-colors"
        >
          GitHub →
        </a>
      </header>

      <div className="w-full flex-1 flex justify-center">
        {!paper ? (
          <div className="w-full flex justify-center pt-12">
            <PaperPicker onPaperReady={setPaper} />
          </div>
        ) : (
          <Chat paper={paper} onReset={() => setPaper(null)} />
        )}
      </div>

      <footer className="mt-8 text-xs text-muted">
        Hybrid retrieval · Cross-encoder reranking · Hierarchical summarization · RAGAS-evaluated
      </footer>
    </main>
  );
}
