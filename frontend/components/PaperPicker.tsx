"use client";

import { useRef, useState } from "react";
import { Upload, Link as LinkIcon, Loader2 } from "lucide-react";
import { ingestArxiv, ingestUpload, type Paper } from "../lib/api";

interface Props {
  onPaperReady: (paper: Paper) => void;
}

export default function PaperPicker({ onPaperReady }: Props) {
  const [url, setUrl] = useState("https://arxiv.org/abs/1706.03762");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  async function handleArxiv(e: React.FormEvent) {
    e.preventDefault();
    if (!url.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const paper = await ingestArxiv(url.trim());
      onPaperReady(paper);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }

  async function handleUpload(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const paper = await ingestUpload(file);
      onPaperReady(paper);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="w-full max-w-2xl">
      <div className="rounded-xl border border-border bg-surface p-6 shadow-lg">
        <h2 className="text-lg font-semibold text-text mb-1">Add a paper</h2>
        <p className="text-sm text-muted mb-5">
          Paste an arXiv link or upload a PDF. First ingest takes ~15–30s —
          we chunk, embed, and build the hierarchical index.
        </p>

        <form onSubmit={handleArxiv} className="flex gap-2 mb-4">
          <div className="flex items-center flex-1 gap-2 px-3 py-2 rounded-md border border-border bg-bg focus-within:border-accent transition-colors">
            <LinkIcon size={16} className="text-muted shrink-0" />
            <input
              type="text"
              value={url}
              onChange={(e) => setUrl(e.target.value)}
              placeholder="https://arxiv.org/abs/…"
              disabled={loading}
              className="flex-1 bg-transparent outline-none text-sm text-text placeholder:text-muted"
            />
          </div>
          <button
            type="submit"
            disabled={loading}
            className="px-4 py-2 rounded-md bg-accent hover:bg-accent/90 text-white text-sm font-medium disabled:opacity-50 transition-colors"
          >
            {loading ? <Loader2 size={16} className="animate-spin" /> : "Ingest"}
          </button>
        </form>

        <div className="flex items-center gap-3 text-xs text-muted mb-4">
          <div className="flex-1 h-px bg-border" />
          or
          <div className="flex-1 h-px bg-border" />
        </div>

        <button
          type="button"
          onClick={() => fileRef.current?.click()}
          disabled={loading}
          className="w-full px-4 py-3 rounded-md border border-dashed border-border hover:border-accent hover:bg-surface/50 transition-colors flex items-center justify-center gap-2 text-sm text-text disabled:opacity-50"
        >
          <Upload size={16} />
          Upload PDF
        </button>
        <input
          ref={fileRef}
          type="file"
          accept=".pdf"
          hidden
          onChange={handleUpload}
        />

        {error && (
          <div className="mt-4 p-3 rounded-md bg-red-950/40 border border-red-900 text-red-300 text-xs">
            {error}
          </div>
        )}
      </div>
    </div>
  );
}
