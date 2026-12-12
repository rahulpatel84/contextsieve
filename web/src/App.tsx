import { useCallback, useEffect, useState } from "react";
import { api, type Doc } from "./api";
import Documents from "./views/Documents";
import Inspector from "./views/Inspector";
import Metrics from "./views/Metrics";
import Playground from "./views/Playground";

type Tab = "documents" | "inspector" | "playground" | "metrics";
const TABS: { id: Tab; label: string }[] = [
  { id: "documents", label: "Documents" },
  { id: "inspector", label: "Inspector" },
  { id: "playground", label: "Query Playground" },
  { id: "metrics", label: "Metrics & Benchmarks" },
];

export default function App() {
  const [tab, setTab] = useState<Tab>("documents");
  const [docs, setDocs] = useState<Doc[]>([]);
  const [docId, setDocId] = useState<string | null>(null);
  const [health, setHealth] = useState<string>("");

  const reload = useCallback(() => {
    api.documents().then((r) => {
      setDocs(r.documents);
      setDocId((cur) => cur ?? r.documents[0]?.doc_id ?? null);
    });
  }, []);

  useEffect(() => {
    reload();
    fetch("/api/health").then((r) => r.json()).then((h) => setHealth((h.embeddings ? "hybrid · " + h.embed_model : "BM25 only") + " · SQLite " + h.journal_mode));
  }, [reload]);

  return (
    <div className="min-h-screen bg-stone-50">
      <header className="border-b border-zinc-200 bg-white">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-3">
          <div className="flex items-baseline gap-3">
            <span className="text-[15px] font-semibold tracking-tight text-zinc-900">ContextSieve</span>
            <span className="text-xs text-zinc-500">document context API for agents</span>
          </div>
          <span className="font-mono text-[11px] text-zinc-400">{health}</span>
        </div>
        <nav className="mx-auto flex max-w-7xl gap-1 px-6">
          {TABS.map((t) => (
            <button key={t.id} onClick={() => setTab(t.id)}
              className={"-mb-px border-b-2 px-3 py-2 text-sm " + (tab === t.id ? "border-zinc-900 font-medium text-zinc-900" : "border-transparent text-zinc-500 hover:text-zinc-800")}>
              {t.label}
            </button>
          ))}
        </nav>
      </header>
      <main className="mx-auto max-w-7xl px-6 py-6">
        {tab === "documents" && <Documents docs={docs} reload={reload} onInspect={(id) => { setDocId(id); setTab("inspector"); }} />}
        {tab === "inspector" && <Inspector docs={docs} docId={docId} setDocId={setDocId} />}
        {tab === "playground" && <Playground docs={docs} />}
        {tab === "metrics" && <Metrics />}
      </main>
    </div>
  );
}
