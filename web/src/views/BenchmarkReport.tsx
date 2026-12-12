import type { ReactNode } from "react";
import { fmt } from "../api";
import { Badge, td, tdNum, th, thNum } from "../ui";

type Row = Record<string, unknown>;
type Col = { key: string; label: string; kind?: "text" | "ratio" | "pct" | "int" | "num" | "ms" | "usd" };

function cell(v: unknown, kind: Col["kind"]): string {
  if (v === null || v === undefined) return "–";
  if (typeof v !== "number") return String(v);
  switch (kind) {
    case "ratio": return fmt(v * 100, 1) + "%";
    case "pct": return fmt(v, 1) + "%";
    case "int": return fmt(Math.round(v));
    case "ms": return fmt(v, v < 1 ? 3 : 1);
    case "usd": return "$" + (v < 0.01 ? v.toFixed(5) : v.toFixed(4));
    default: return fmt(v, 2);
  }
}

export function MTable({ rows, cols }: { rows: Row[]; cols: Col[] }) {
  return (
    <div className="overflow-x-auto rounded-md border border-zinc-200">
      <table className="w-full">
        <thead className="border-b border-zinc-200 bg-stone-50">
          <tr>{cols.map((c) => <th key={c.key} className={c.kind && c.kind !== "text" ? thNum : th}>{c.label}</th>)}</tr>
        </thead>
        <tbody className="divide-y divide-zinc-100">
          {rows.map((r, i) => (
            <tr key={i}>
              {cols.map((c) => (
                <td key={c.key} className={c.kind && c.kind !== "text" ? tdNum : td + (c.key === "label" ? " whitespace-nowrap" : "")}>{cell(r[c.key], c.kind)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Section({ title, note, children }: { title: string; note?: string; children: ReactNode }) {
  return (
    <div className="space-y-2">
      <div className="text-sm font-medium text-zinc-900">{title}</div>
      {note && <div className="text-xs text-zinc-500">{note}</div>}
      {children}
    </div>
  );
}

const A_COLS: Col[] = [
  { key: "label", label: "Method" }, { key: "p_at_1", label: "P@1", kind: "ratio" }, { key: "p_at_5", label: "P@5", kind: "ratio" },
  { key: "mrr", label: "MRR", kind: "num" }, { key: "r_at_5", label: "R@5", kind: "ratio" }, { key: "fpr_negative", label: "FPR (neg.)", kind: "ratio" },
  { key: "mean_tokens", label: "Mean tokens", kind: "int" }, { key: "reduction_pct", label: "Reduction", kind: "pct" },
  { key: "p50_ms", label: "p50 ms", kind: "ms" }, { key: "p95_ms", label: "p95 ms", kind: "ms" }, { key: "cost_per_query_usd", label: "$ / query", kind: "usd" },
];
const B_COLS: Col[] = [
  { key: "label", label: "Method" }, { key: "evidence_accuracy", label: "Evidence acc.", kind: "ratio" },
  { key: "prerequisite_completeness", label: "All spans", kind: "ratio" }, { key: "multi_section_completeness", label: "Multi-section", kind: "ratio" },
  { key: "mean_tokens", label: "Mean tokens", kind: "int" }, { key: "reduction_pct", label: "Reduction", kind: "pct" },
  { key: "p50_ms", label: "p50 ms", kind: "ms" }, { key: "p95_ms", label: "p95 ms", kind: "ms" }, { key: "cost_per_query_usd", label: "$ / query", kind: "usd" },
];

/* eslint-disable @typescript-eslint/no-explicit-any */
export default function BenchmarkReport({ data }: { data: any }) {
  const a = data.track_a, b = data.track_b, mt = data.multi_turn, sec = data.security;
  const turnRows = (mt?.methods ?? []).map((m: any) => {
    const r: Row = { label: m.label };
    (m.cumulative_tokens_by_turn ?? []).forEach((v: number, i: number) => { r["t" + (i + 1)] = v; });
    return { ...r, reduction_vs_full_file_pct: m.reduction_vs_full_file_pct, session_cost_uncached_usd: m.session_cost_uncached_usd,
      session_cost_cached_usd: m.session_cost_cached_usd, turn_evidence_accuracy: m.turn_evidence_accuracy };
  });
  const price = data.pricing ? data.pricing.model + ": $" + data.pricing.uncached_usd_per_1m + "/1M, cached $" + data.pricing.cached_usd_per_1m + "/1M" : "";
  return (
    <div className="space-y-8">
      <div className="flex flex-wrap items-center gap-2 text-xs text-zinc-500">
        <Badge>generated {String(data.generated_at)}</Badge>
        <Badge>{data.environment?.tokenizer}</Badge>
        <Badge>{data.environment?.repeats_per_query} timed runs / query</Badge>
        <Badge>{price}</Badge>
        {data.quick && <Badge tone="amber">quick run</Badge>}
      </div>
      {a && (
        <Section title="Track A · open skill-routing benchmark"
          note={a.corpus.files + " .og files, " + a.corpus.hachi_node_count + " nodes, " + Object.entries(a.corpus.probes).map(([k, v]) => v + " " + k).join(" / ") + " probes · full corpus " + fmt(a.corpus.full_corpus_tokens) + " tokens"}>
          <MTable rows={a.methods} cols={A_COLS} />
        </Section>
      )}
      {b && (
        <Section title="Track B · multi-format long-document QA"
          note={b.dataset.queries + " queries (" + b.dataset.multi_section + " multi-section) over " + b.documents.length + " documents; evidence = gold span contained in delivered context"}>
          <MTable rows={b.methods} cols={B_COLS} />
          {Object.entries(b.by_bucket ?? {}).map(([k, rows]) => (
            <div key={k} className="pt-2">
              <div className="mb-1 text-xs font-medium uppercase tracking-wide text-zinc-500">{k} documents</div>
              <MTable rows={rows as Row[]} cols={B_COLS} />
            </div>
          ))}
        </Section>
      )}
      {mt && (
        <Section title="Multi-turn sessions · cumulative billed input tokens" note={mt.sessions + " sessions × 5 turns. " + mt.model}>
          <MTable rows={turnRows} cols={[
            { key: "label", label: "Method" }, { key: "t1", label: "Turn 1", kind: "int" }, { key: "t2", label: "Turn 2", kind: "int" },
            { key: "t3", label: "Turn 3", kind: "int" }, { key: "t4", label: "Turn 4", kind: "int" }, { key: "t5", label: "Turn 5", kind: "int" },
            { key: "reduction_vs_full_file_pct", label: "vs full-file", kind: "pct" }, { key: "session_cost_uncached_usd", label: "$ uncached", kind: "usd" },
            { key: "session_cost_cached_usd", label: "$ cached", kind: "usd" }, { key: "turn_evidence_accuracy", label: "Turn evidence", kind: "ratio" },
          ]} />
          <div className="text-xs text-zinc-500">Prefix stability: {fmt(mt.prefix_stability.rerun_byte_identical_pct, 1)}% of turns byte-identical on rerun, header line stable in {fmt(mt.prefix_stability.header_line_stable_pct, 1)}% ({mt.prefix_stability.n_turns} turns).</div>
        </Section>
      )}
      {data.ablations && (
        <Section title="Ablations (Track B queries)">
          <MTable rows={data.ablations} cols={B_COLS} />
        </Section>
      )}
      {sec && (
        <Section title="Security stress test" note={sec.method}>
          <MTable rows={[
            { label: "::assertion payloads ingested", v: sec.assertion_payloads }, { label: "stored inert (blocked)", v: sec.assertions_stored_inert },
            { label: "canary files created (executions)", v: sec.canary_files_created }, { label: "assertion pass rate", v: sec.assertion_pass_rate_pct + "%" },
            { label: "routing-keyword injections", v: sec.keyword_injections }, { label: "neutralised before indexing", v: sec.keyword_injections_neutralised },
            { label: "keyword injection block rate", v: sec.keyword_injection_block_rate_pct + "%" },
            { label: "benign strings falsely flagged", v: sec.benign_false_positives + " / " + sec.benign_strings },
          ]} cols={[{ key: "label", label: "Check" }, { key: "v", label: "Result", kind: "int" }]} />
        </Section>
      )}
      <Section title="Notes">
        <ul className="list-disc space-y-1 pl-5 text-xs text-zinc-600">
          {(data.notes ?? []).map((n: string, i: number) => <li key={i}>{n}</li>)}
          {data.llm_judge && <li>LLM judge: {data.llm_judge.status}{data.llm_judge.reason ? " (" + data.llm_judge.reason + ")" : ""}</li>}
        </ul>
      </Section>
    </div>
  );
}
