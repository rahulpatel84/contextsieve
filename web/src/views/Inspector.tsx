import { useEffect, useMemo, useState } from "react";
import { api, cite, fmt, type Doc, type DocNode, type Edge, type Passage } from "../api";
import { Badge, Card, Empty } from "../ui";

export default function Inspector({ docs, docId, setDocId }: { docs: Doc[]; docId: string | null; setDocId: (id: string) => void }) {
  const [nodes, setNodes] = useState<DocNode[]>([]);
  const [edges, setEdges] = useState<Edge[]>([]);
  const [sel, setSel] = useState<string | null>(null);
  const [passages, setPassages] = useState<Passage[]>([]);
  const doc = docs.find((d) => d.doc_id === docId) ?? null;

  useEffect(() => {
    if (!docId) return;
    setSel(null);
    Promise.all([api.nodes(docId), api.edges(docId)]).then(([n, e]) => {
      setNodes(n.nodes);
      setEdges(e.edges);
      if (n.nodes.length) setSel(n.nodes[0].node_id);
    });
  }, [docId]);

  useEffect(() => {
    if (docId && sel) api.passages(docId, sel).then((p) => setPassages(p.passages));
  }, [docId, sel]);

  const node = useMemo(() => nodes.find((n) => n.node_id === sel) ?? null, [nodes, sel]);
  const outgoing = edges.filter((e) => e.src === sel && e.kind !== "parent");
  const incoming = edges.filter((e) => e.dst === sel && e.kind !== "parent");
  const nodeWarnings = doc?.warnings.filter((w) => w.node_id === sel) ?? [];

  if (!docs.length) return <Empty>Upload a document first.</Empty>;

  return (
    <div className="space-y-4">
      <div className="flex items-center gap-3">
        <select value={docId ?? ""} onChange={(e) => setDocId(e.target.value)} className="rounded-md border border-zinc-200 bg-white px-2.5 py-1.5 text-sm">
          <option value="" disabled>Select a document</option>
          {docs.map((d) => <option key={d.doc_id} value={d.doc_id}>{d.title} ({d.source_format})</option>)}
        </select>
        {doc && <span className="num text-xs text-zinc-500">{fmt(doc.tokens)} tokens · {doc.node_count} sections · {doc.passage_count} passages · {doc.edge_count} edges</span>}
      </div>
      {!docId ? <Empty>Select a document to inspect.</Empty> : (
        <div className="grid grid-cols-12 gap-4">
          <div className="col-span-4">
            <Card title="Sections">
              <ul className="-m-2 max-h-[70vh] overflow-y-auto">
                {nodes.map((n) => (
                  <li key={n.node_id}>
                    <button onClick={() => setSel(n.node_id)}
                      className={"flex w-full items-center justify-between rounded px-2 py-1 text-left text-sm " + (n.node_id === sel ? "bg-zinc-900 text-white" : "text-zinc-700 hover:bg-stone-100")}
                      style={{ paddingLeft: 8 + Math.max(0, n.level - 1) * 12 }}>
                      <span className="truncate">{n.heading}</span>
                      <span className={"num ml-2 shrink-0 text-[11px] " + (n.node_id === sel ? "text-zinc-300" : "text-zinc-400")}>{fmt(n.tokens)}</span>
                    </button>
                  </li>
                ))}
              </ul>
            </Card>
          </div>
          <div className="col-span-8 space-y-4">
            {node && (
              <Card title={node.path.join(" › ")} right={<span className="num text-xs text-zinc-500">{fmt(node.tokens)} tokens</span>}>
                <div className="mb-3 flex flex-wrap items-center gap-1.5">
                  <Badge>{node.node_type}</Badge>
                  <Badge tone="stone">scope: {node.scope}</Badge>
                  <span className="font-mono text-[11px] text-zinc-500">{node.node_id}</span>
                  <span className="num text-[11px] text-zinc-500">· {cite(node.citation)}</span>
                </div>
                {node.keywords.length > 0 && (
                  <div className="mb-3 flex flex-wrap gap-1">{node.keywords.map((k) => <span key={k} className="rounded bg-stone-100 px-1.5 py-0.5 text-[11px] text-stone-600">{k}</span>)}</div>
                )}
                {node.assertions.length > 0 && (
                  <div className="mb-3 rounded-md border border-zinc-200 bg-stone-50 p-2 text-xs text-zinc-600">
                    <div className="mb-1 font-medium text-zinc-700">::assertion (inert, never executed)</div>
                    {node.assertions.map((a, i) => <div key={i} className="font-mono">{a.raw}</div>)}
                  </div>
                )}
                {nodeWarnings.map((w, i) => (
                  <div key={i} className="mb-2 text-xs text-amber-800"><Badge tone="amber">{w.type}</Badge> {w.message}</div>
                ))}
                <pre className="max-h-72 overflow-auto whitespace-pre-wrap rounded-md bg-stone-50 p-3 font-mono text-xs text-zinc-800">{node.text}</pre>
              </Card>
            )}
            <Card title={"Passages (" + passages.length + ")"}>
              <div className="space-y-2">
                {passages.map((p) => (
                  <div key={p.passage_id} className="rounded-md border border-zinc-200 p-2.5">
                    <div className="num mb-1 flex justify-between text-[11px] text-zinc-500">
                      <span className="font-mono">{p.passage_id} · {p.block_type}</span>
                      <span>{fmt(p.tokens)} tok · {cite(p.citation)}</span>
                    </div>
                    <div className="line-clamp-4 whitespace-pre-wrap text-xs text-zinc-700">{p.text}</div>
                  </div>
                ))}
              </div>
            </Card>
            <Card title="Prerequisite & cross-reference edges">
              {outgoing.length + incoming.length === 0 ? <div className="text-xs text-zinc-500">No explicit or structural edges for this section.</div> : (
                <ul className="space-y-1 text-xs">
                  {outgoing.map((e, i) => (
                    <li key={"o" + i}><Badge tone={e.kind === "requires" ? "amber" : "zinc"}>{e.kind}</Badge> → <button className="font-mono underline decoration-zinc-300" onClick={() => setSel(e.dst)}>{e.dst}</button> <span className="text-zinc-400">{e.explicit ? "explicit" : "structural"} · {e.evidence}</span></li>
                  ))}
                  {incoming.map((e, i) => (
                    <li key={"i" + i}><Badge tone="stone">{e.kind}</Badge> ← <button className="font-mono underline decoration-zinc-300" onClick={() => setSel(e.src)}>{e.src}</button> <span className="text-zinc-400">{e.explicit ? "explicit" : "structural"}</span></li>
                  ))}
                </ul>
              )}
            </Card>
          </div>
        </div>
      )}
    </div>
  );
}
