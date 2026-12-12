import { useState } from "react";
import { api, cite, fmt, type Doc, type ResolveResponse, type SearchResponse } from "../api";
import { Badge, Button, Card, Empty, ErrorNote, Segmented, Stat, Toggle, td, tdNum, th, thNum } from "../ui";

const newSession = () => "sess_" + Math.random().toString(36).slice(2, 10);

type Turn = { turn: number | null; query: string; delivered: number; whole: number; saved: number; reduction: number; latency: number; fallback: string | null };

export default function Playground({ docs }: { docs: Doc[] }) {
  const [query, setQuery] = useState("");
  const [scope, setScope] = useState<string[]>([]);
  const [sessionId, setSessionId] = useState(newSession());
  const [mode, setMode] = useState<"passage" | "section">("passage");
  const [dedup, setDedup] = useState(true);
  const [prereqs, setPrereqs] = useState(true);
  const [fallback, setFallback] = useState(true);
  const [multiTurn, setMultiTurn] = useState(true);
  const [topK, setTopK] = useState("");
  const [budget, setBudget] = useState("");
  const [res, setRes] = useState<ResolveResponse | null>(null);
  const [search, setSearch] = useState<SearchResponse | null>(null);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [showPacked, setShowPacked] = useState(true);

  const body = () => ({
    query,
    doc_ids: scope.length ? scope : null,
    mode,
    ...(topK ? { top_k: Number(topK) } : {}),
  });

  async function run() {
    if (!query.trim()) return;
    setBusy(true);
    setError(null);
    setSearch(null);
    try {
      const r = await api.resolve({
        ...body(),
        session_id: multiTurn ? sessionId : null,
        dedup,
        include_prereqs: prereqs,
        fallback,
        ...(budget ? { token_budget: Number(budget) } : {}),
      });
      setRes(r);
      const m = r.metrics;
      setTurns((t) => [...(multiTurn ? t : []), { turn: r.turn, query, delivered: m.tokens_delivered, whole: m.whole_doc_tokens, saved: m.dedup_tokens_saved, reduction: m.reduction_pct, latency: m.latency_ms, fallback: m.fallback_reason }]);
    } catch (e) {
      setError(String((e as Error).message));
    } finally {
      setBusy(false);
    }
  }

  async function runSearch() {
    if (!query.trim()) return;
    setBusy(true);
    setError(null);
    try {
      setSearch(await api.search({ ...body(), top_k: topK ? Number(topK) : 10 }));
    } catch (e) {
      setError(String((e as Error).message));
    } finally {
      setBusy(false);
    }
  }

  async function reset() {
    await api.deleteSession(sessionId);
    setSessionId(newSession());
    setTurns([]);
    setRes(null);
  }

  if (!docs.length) return <Empty>Upload a document first.</Empty>;
  const cumDelivered = turns.reduce((a, t) => a + t.delivered, 0);
  const cumSaved = turns.reduce((a, t) => a + t.saved, 0);
  const cumWhole = turns.length ? turns[0].whole : 0;

  return (
    <div className="space-y-4">
      <Card title="Query">
        <form onSubmit={(e) => { e.preventDefault(); run(); }} className="space-y-3">
          <div className="flex gap-2">
            <input value={query} onChange={(e) => setQuery(e.target.value)} placeholder="Ask something about your documents…"
              className="flex-1 rounded-md border border-zinc-200 bg-white px-3 py-2 text-sm outline-none focus:border-zinc-400" />
            <Button type="submit" disabled={busy}>Resolve</Button>
            <Button variant="ghost" onClick={runSearch} disabled={busy}>Search only</Button>
          </div>
          <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
            <Segmented value={mode} onChange={setMode} options={[{ value: "passage", label: "Passage-level" }, { value: "section", label: "Section-level" }]} />
            <Toggle label="Session dedup" checked={dedup} onChange={setDedup} />
            <Toggle label="Prerequisites" checked={prereqs} onChange={setPrereqs} />
            <Toggle label="Whole-file fallback" checked={fallback} onChange={setFallback} />
            <Toggle label="Multi-turn session" checked={multiTurn} onChange={setMultiTurn} />
            <label className="flex items-center gap-1.5 text-sm text-zinc-600">top_k
              <input value={topK} onChange={(e) => setTopK(e.target.value.replace(/\D/g, ""))} placeholder="auto" className="num w-14 rounded border border-zinc-200 px-1.5 py-0.5 text-sm" />
            </label>
            <label className="flex items-center gap-1.5 text-sm text-zinc-600">token budget
              <input value={budget} onChange={(e) => setBudget(e.target.value.replace(/\D/g, ""))} placeholder="none" className="num w-16 rounded border border-zinc-200 px-1.5 py-0.5 text-sm" />
            </label>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs text-zinc-500">Scope:</span>
            <button type="button" onClick={() => setScope([])} className={"rounded border px-2 py-0.5 text-xs " + (scope.length === 0 ? "border-zinc-900 bg-zinc-900 text-white" : "border-zinc-200 text-zinc-600")}>All documents</button>
            {docs.map((d) => (
              <button type="button" key={d.doc_id} onClick={() => setScope((s) => (s.includes(d.doc_id) ? s.filter((x) => x !== d.doc_id) : [...s, d.doc_id]))}
                className={"max-w-56 truncate rounded border px-2 py-0.5 text-xs " + (scope.includes(d.doc_id) ? "border-zinc-900 bg-zinc-900 text-white" : "border-zinc-200 text-zinc-600")}>
                {d.title}
              </button>
            ))}
          </div>
          <div className="flex items-center gap-2 text-xs text-zinc-500">
            session_id <span className="font-mono text-zinc-800">{sessionId}</span>
            <button type="button" onClick={reset} className="underline decoration-zinc-300 hover:text-zinc-800">new session</button>
          </div>
        </form>
        <div className="mt-3"><ErrorNote error={error} /></div>
      </Card>

      {res && (
        <div className="grid grid-cols-2 gap-3 md:grid-cols-6">
          <Stat label="Tokens delivered" value={fmt(res.metrics.tokens_delivered)} hint="tiktoken cl100k_base" />
          <Stat label="Whole-doc tokens" value={fmt(res.metrics.whole_doc_tokens)} hint="full-file injection" />
          <Stat label="Reduction" value={fmt(res.metrics.reduction_pct, 1) + "%"} />
          <Stat label="Latency" value={fmt(res.metrics.latency_ms, 1) + " ms"} hint={"ranking " + fmt(res.metrics.retrieval_ms, 1) + " ms"} />
          <Stat label="Dedup saved" value={fmt(res.metrics.dedup_tokens_saved)} hint={res.metrics.already_delivered_ids.length + " items skipped"} />
          <Stat label="Fallback" value={res.metrics.fallback_reason ?? "none"} hint={res.metrics.dense_used ? "hybrid BM25 + vector" : "BM25 only"} />
        </div>
      )}

      {turns.length > 0 && (
        <Card title="Turns" right={<span className="num text-xs text-zinc-500">cumulative {fmt(cumDelivered)} delivered · {fmt(cumSaved)} saved by dedup · whole-doc per turn {fmt(cumWhole)}</span>}>
          <div className="-m-4 overflow-x-auto">
            <table className="w-full">
              <thead className="border-b border-zinc-200 bg-stone-50"><tr>
                <th className={th}>Turn</th><th className={th}>Query</th><th className={thNum}>Delivered</th><th className={thNum}>Cumulative</th><th className={thNum}>Dedup saved</th><th className={thNum}>Reduction</th><th className={thNum}>Latency</th><th className={th}>Fallback</th>
              </tr></thead>
              <tbody className="divide-y divide-zinc-100">
                {turns.map((t, i) => (
                  <tr key={i}>
                    <td className={tdNum + " text-left"}>{t.turn ?? "–"}</td>
                    <td className={td + " max-w-md truncate"}>{t.query}</td>
                    <td className={tdNum}>{fmt(t.delivered)}</td>
                    <td className={tdNum}>{fmt(turns.slice(0, i + 1).reduce((a, x) => a + x.delivered, 0))}</td>
                    <td className={tdNum}>{fmt(t.saved)}</td>
                    <td className={tdNum}>{fmt(t.reduction, 1)}%</td>
                    <td className={tdNum}>{fmt(t.latency, 1)} ms</td>
                    <td className={td}>{t.fallback ?? "–"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {search && (
        <Card title={"Ranked candidates (" + search.results.length + " of " + search.metrics.candidate_count + ")"} right={<span className="num text-xs text-zinc-500">{fmt(search.metrics.latency_ms, 1)} ms · {search.metrics.dense_used ? "hybrid" : "BM25 only"}</span>}>
          <div className="-m-4 overflow-x-auto">
            <table className="w-full">
              <thead className="border-b border-zinc-200 bg-stone-50"><tr>
                <th className={th}>#</th><th className={th}>Unit</th><th className={thNum}>Fused</th><th className={thNum}>BM25 (rank)</th><th className={thNum}>Dense (rank)</th><th className={thNum}>Tokens</th>
              </tr></thead>
              <tbody className="divide-y divide-zinc-100">
                {search.results.map((r) => (
                  <tr key={r.doc_id + r.unit_id}>
                    <td className={tdNum + " text-left"}>{r.rank}</td>
                    <td className={td}><div className="font-medium">{r.path.join(" › ")}</div><div className="font-mono text-[11px] text-zinc-400">{r.unit_id} · {cite(r.citation)}</div></td>
                    <td className={tdNum}>{r.scores.fused?.toFixed(4) ?? "–"}</td>
                    <td className={tdNum}>{r.scores.bm25 !== undefined ? r.scores.bm25.toFixed(2) + " (" + r.scores.bm25_rank + ")" : "–"}</td>
                    <td className={tdNum}>{r.scores.dense !== undefined ? r.scores.dense.toFixed(3) + " (" + r.scores.dense_rank + ")" : "–"}</td>
                    <td className={tdNum}>{fmt(r.tokens)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      )}

      {res && (
        <div className="grid grid-cols-12 gap-4">
          <div className="col-span-5">
            <Card title={"Citations (" + res.items.length + ")"}>
              {res.items.length === 0 ? <div className="text-xs text-zinc-500">Nothing new to deliver — everything relevant was already sent in this session.</div> : (
                <ul className="space-y-2">
                  {res.items.map((it) => (
                    <li key={it.doc_id + it.unit_id} className="rounded-md border border-zinc-200 p-2.5">
                      <div className="flex items-center justify-between gap-2">
                        <span className="truncate text-sm font-medium">{it.path.join(" › ")}</span>
                        <Badge tone={it.role === "prerequisite" ? "amber" : it.role === "fallback" ? "stone" : "zinc"}>{it.role}</Badge>
                      </div>
                      <div className="num mt-1 font-mono text-[11px] text-zinc-500">{it.kind} · {it.unit_id} · {fmt(it.tokens)} tok</div>
                      <div className="num text-[11px] text-zinc-500">{cite(it.citation)}</div>
                    </li>
                  ))}
                </ul>
              )}
              {res.metrics.already_delivered_ids.length > 0 && (
                <div className="mt-3 text-[11px] text-zinc-500">Skipped (already delivered): <span className="font-mono">{res.metrics.already_delivered_ids.join(", ")}</span></div>
              )}
            </Card>
          </div>
          <div className="col-span-7">
            <Card title="Packed context" right={<div className="flex items-center gap-3"><span className="font-mono text-[11px] text-zinc-400">prefix {res.cache.prefix_hash || "–"}</span><button onClick={() => setShowPacked(!showPacked)} className="text-xs text-zinc-500 underline decoration-zinc-300">{showPacked ? "hide" : "show"}</button></div>}>
              <div className="mb-2 text-[11px] text-zinc-500">Canonical order: {res.cache.canonical_order}</div>
              {showPacked && <pre className="max-h-[60vh] overflow-auto whitespace-pre-wrap rounded-md bg-stone-50 p-3 font-mono text-xs text-zinc-800">{res.packed_context || "(empty)"}</pre>}
            </Card>
          </div>
        </div>
      )}
    </div>
  );
}
