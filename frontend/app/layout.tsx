import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "SciChat — Research Paper Assistant",
  description:
    "Upload a paper, ask anything. Grounded answers with citations, powered by hybrid retrieval and hierarchical summarization.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}