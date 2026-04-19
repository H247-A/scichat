"use client";

import { useState } from "react";
import { ChevronDown, ChevronRight, BookOpen } from "lucide-react";
import type { Citation } from "../lib/api";

export default function CitationList({ citations }: { citations: Citation[] }) {
  const [open, setOpen] = useState(false);
  if (!citations.length) return null;

  return (
    <div className="mt-4 text-sm">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        className="flex items-center gap-1.5 text-muted hover:text-text transition-colors"
      >
        {open ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
        <BookOpen size={14} />
        <span>
          {citations.length} source{citations.length > 1 ? "s" : ""}
        </span>
      </button>

      {open && (
        <div className="mt-2 space-y-2">
          {citations.map((c, i) => (
            <div
              key={c.chunk_id}
              className="p-3 rounded-md border border-border bg-bg/50 text-xs"
            >
              <div className="flex items-center gap-2 text-muted mb-1.5">
                <span className="font-mono text-accent">[{i + 1}]</span>
                {c.section && <span className="text-text">{c.section}</span>}
                {c.page && <span>· p.{c.page}</span>}
              </div>
              <div className="text-text/80 leading-relaxed">{c.snippet}</div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
