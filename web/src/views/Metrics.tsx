import { useEffect, useState } from "react";
import { api, fmt, type BenchmarksResponse, type MetricsResponse } from "../api";
import { Badge, Button, Card, Empty, Stat, td, tdNum, th, thNum } from "../ui";
import BenchmarkReport from "./BenchmarkReport";

function JsonTable({ data }: { data: unknown }) {
  if (Array.isArray(data) && data.length && typeof data[0] === "object" && data[0] !== null) {
    const cols = Array.from(new Set(data.flatMap((r) => Object.keys(r as Record<string, unknown>))));
    return (
      <div className="overflow-x-auto">
        <table className="w-full">
          <thead className="border-b border-zinc-200 bg-stone-50"><tr>{cols.map((c) => <th key={c} className={th}>{c}</th>)}</tr></thead>
          <tbody className="divide-y divide-zinc-100">
            {data.map((r, i) => (
              <tr key={i}>{cols.map((c) => {
                const v = (r as Record<string, unknown>)[c];
                return <td key={c} className={typeof v === "number" ? tdNum : td}>{typeof v === "number" ? fmt(v, Number.isInteger(v) ? 0 : 2) : typeof v === "object" ? JSON.stringify(v) : String(v ?? "–")}</td>;
              })}</tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }
  if (data && typeof data === "object") {
    const obj = data as Record<string, unknown>;
    return (
      <div className="space-y-3">
        {Object.entries(obj).map(([k, v]) => (
          <div key={k}>
            <div className="mb-1 text-xs font-medium text-zinc-600">{k}</div>
            {typeof v === "object" && v !== null ? <JsonTable data={v} /> : <div className="num text-sm">{String(v)}</div>}
          </div>
        ))}
      </div>
    );
  }
  return <div className="num text-sm">{String(data)}</div>;
}

export default function Metrics() {
  const [m, setM] = useState<MetricsResponse | null>(null);
  const [b, setB] = useState<BenchmarksResponse | null>(null);
  const load = () => {
    api.metrics().then(setM);
    api.benchmarks().then(setB);
  };
  useEffect(load, []);
  const r = m?.endpoints["resolve"];
  const s = m?.endpoints["search"];
  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <div className="text-xs text-zinc-500">Live telemetry from this server's query log. Every number is measured, nothing is estimated.</div>
        <Button variant="ghost" onClick={load}>Refresh</Button>
      </div>
      {!m ? <Empty>Loading…</Empty> : (
        <>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-6">
            <Stat label="Resolve p50" value={r ? fmt(r.latency_p50_ms, 1) + " ms" : "–"} hint={r ? r.count + " queries" : "no queries yet"} />
            <Stat label="Resolve p95" value={r ? fmt(r.latency_p95_ms, 1) + " ms" : "–"} />
            <Stat label="Search p50 / p95" value={s ? fmt(s.latency_p50_ms, 1) + " / " + fmt(s.latency_p95_ms, 1) : "–"} hint="ms" />
            <Stat label="Avg token reduction" value={r?.avg_reduction_pct != null ? fmt(r.avg_reduction_pct, 1) + "%" : "–"} hint="vs whole-doc injection" />
            <Stat label="Dedup tokens saved" value={r ? fmt(r.dedup_tokens_saved_total) : "–"} />
            <Stat label="Documents" value={fmt(m.documents.count)} hint={fmt(m.documents.tokens) + " tokens · " + m.storage.journal_mode} />
          </div>
          <Card title="Endpoints">
            <div className="-m-4 overflow-x-auto">
              <table className="w-full">
                <thead className="border-b border-zinc-200 bg-stone-50"><tr>
                  <th className={th}>Endpoint</th><th className={thNum}>Count</th><th className={thNum}>p50 ms</th><th className={thNum}>p95 ms</th><th className={thNum}>Ranking p50</th><th className={thNum}>Avg reduction</th><th className={thNum}>Delivered</th><th className={thNum}>Whole-doc</th><th className={th}>Fallbacks</th>
                </tr></thead>
                <tbody className="divide-y divide-zinc-100">
                  {Object.entries(m.endpoints).map(([k, e]) => (
                    <tr key={k}>
                      <td className={td + " font-mono"}>{k}</td><td className={tdNum}>{e.count}</td><td className={tdNum}>{fmt(e.latency_p50_ms, 2)}</td><td className={tdNum}>{fmt(e.latency_p95_ms, 2)}</td>
                      <td className={tdNum}>{fmt(e.retrieval_p50_ms, 2)}</td><td className={tdNum}>{e.avg_reduction_pct != null ? fmt(e.avg_reduction_pct, 1) + "%" : "–"}</td>
                      <td className={tdNum}>{fmt(e.tokens_delivered_total)}</td><td className={tdNum}>{fmt(e.whole_doc_tokens_total)}</td>
                      <td className={td}>{Object.entries(e.fallbacks).map(([f, n]) => <Badge key={f}>{f}: {n}</Badge>)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {Object.keys(m.endpoints).length === 0 && <div className="p-4"><Empty>No queries logged yet.</Empty></div>}
            </div>
          </Card>
          <Card title="Recent queries">
            <div className="-m-4 max-h-80 overflow-auto">
              <table className="w-full">
                <thead className="sticky top-0 border-b border-zinc-200 bg-stone-50"><tr>
                  <th className={th}>Time (UTC)</th><th className={th}>Endpoint</th><th className={th}>Query</th><th className={thNum}>Latency</th><th className={thNum}>Delivered</th><th className={thNum}>Reduction</th><th className={thNum}>Dedup</th>
                </tr></thead>
                <tbody className="divide-y divide-zinc-100">
                  {m.recent.map((q) => (
                    <tr key={q.id}>
                      <td className={td + " num whitespace-nowrap text-xs"}>{q.ts.replace("T", " ").slice(0, 19)}</td>
                      <td className={td + " font-mono text-xs"}>{q.endpoint}</td>
                      <td className={td + " max-w-xs truncate"}>{q.query}</td>
                      <td className={tdNum}>{fmt(q.latency_ms, 1)} ms</td>
                      <td className={tdNum}>{fmt(q.tokens_delivered)}</td>
                      <td className={tdNum}>{q.reduction_pct != null ? fmt(q.reduction_pct, 1) + "%" : "–"}</td>
                      <td className={tdNum}>{fmt(q.dedup_tokens_saved)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </>
      )}
      <Card title="Benchmarks" right={b && <Badge tone={b.status === "ready" ? "zinc" : "stone"}>{b.status}</Badge>}>
        {!b ? <Empty>Loading…</Empty> : b.status === "pending" ? (
          <Empty>
            <div className="font-medium text-zinc-700">Phase 2 benchmark results will appear here</div>
            <div className="mt-1 text-xs">{b.message}</div>
          </Empty>
        ) : (
          <div className="space-y-6">
            {b.results.map((res) => (
              <div key={res.file}>
                <div className="mb-2 font-mono text-xs text-zinc-500">{res.file}</div>
                {res.error ? <div className="text-xs text-red-700">{res.error}</div>
                  : (res.data as { kind?: string } | undefined)?.kind === "contextsieve_benchmarks" ? <BenchmarkReport data={res.data} />
                  : <JsonTable data={res.data} />}
              </div>
            ))}
          </div>
        )}
      </Card>
    </div>
  );
}
