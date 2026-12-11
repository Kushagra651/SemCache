import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "SemCache — Semantic Caching & Complexity-Based LLM Router",
  description:
    "LLM inference optimization gateway cutting API latency and token spend via semantic caching, complexity routing, and automatic provider failover.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-[#060911] font-sans text-slate-200 antialiased selection:bg-emerald-500/30 selection:text-emerald-200">
        {children}
      </body>
    </html>
  );
}
