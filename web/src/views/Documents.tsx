import { Fragment, useRef, useState } from "react";
import { api, fmt, type Doc } from "../api";
import { Badge, Button, Card, Empty, ErrorNote, td, tdNum, th, thNum } from "../ui";

export default function Documents({ docs, reload, onInspect }: { docs: Doc[]; reload: () => void; onInspect: (id: string) => void }) {
  const input = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [last, setLast] = useState<Doc | null>(null);
  const [open, setOpen] = useState<string | null>(null);
  const [drag, setDrag] = useState(false);

  async function upload(files: FileList | null) {
    if (!files || !files.length) return;
    setBusy(true);
    setError(null);
    try {
      for (const f of Array.from(files)) setLast(await api.upload(f));
      reload();
    } catch (e) {
      setError(String((e as Error).message));
    } finally {
      setBusy(false);
      if (input.current) input.current.value = "";
    }
  }

  async function remove(id: string) {
    await api.remove(id);
    reload();
  }

  return (
    <div className="space-y-4">
      <Card title="Upload">
        <div
          onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => { e.preventDefault(); setDrag(false); upload(e.dataTransfer.files); }}
          className={"flex flex-col items-center justify-center gap-2 rounded-md border border-dashed px-4 py-8 " + (drag ? "border-zinc-500 bg-zinc-50" : "border-zinc-300")}
        >
          <div className="text-sm text-zinc-600">Drop PDF, DOCX, Markdown, HTML or .og files here</div>
          <div className="text-xs text-zinc-400">Parsed, split into sections and passages, and pre-indexed (BM25 + vectors) on upload</div>
          <input ref={input} type="file" multiple accept=".pdf,.docx,.md,.markdown,.mdx,.txt,.html,.htm,.og" className="hidden" onChange={(e) => upload(e.target.files)} />
          <Button onClick={() => input.current?.click()} disabled={busy}>{busy ? "Indexing…" : "Choose files"}</Button>
        </div>
        <div className="mt-3 space-y-2">
          <ErrorNote error={error} />
          {last && (
            <div className="num text-xs text-zinc-500">
              {last.deduplicated ? "Already indexed: " : "Indexed "}<span className="text-zinc-800">{last.title}</span> · {fmt(last.tokens)} tokens · {last.node_count} sections · {last.passage_count} passages · parse {fmt(last.parse_ms, 1)} ms · index {fmt(last.index_ms, 1)} ms
            </div>
          )}
        </div>
      </Card>

      <Card title={"Documents (" + docs.length + ")"}>
        {docs.length === 0 ? (
          <Empty>No documents yet.</Empty>
        ) : (
          <div className="-m-4 overflow-x-auto">
            <table className="w-full">
              <thead className="border-b border-zinc-200 bg-stone-50">
                <tr>
                  <th className={th}>Title</th>
                  <th className={th}>Format</th>
                  <th className={thNum}>Tokens</th>
                  <th className={thNum}>Sections</th>
                  <th className={thNum}>Passages</th>
                  <th className={thNum}>Edges</th>
                  <th className={thNum}>Pages</th>
                  <th className={th}>Security</th>
                  <th className={th}></th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-100">
                {docs.map((d) => (
                  <Fragment key={d.doc_id}>
                    <tr className="hover:bg-stone-50">
                      <td className={td}>
                        <div className="font-medium">{d.title}</div>
                        <div className="font-mono text-[11px] text-zinc-400">{d.doc_id} · {d.filename}</div>
                      </td>
                      <td className={td}><Badge>{d.source_format}</Badge></td>
                      <td className={tdNum}>{fmt(d.tokens)}</td>
                      <td className={tdNum}>{d.node_count}</td>
                      <td className={tdNum}>{d.passage_count}</td>
                      <td className={tdNum}>{d.edge_count}</td>
                      <td className={tdNum}>{d.page_count ?? "–"}</td>
                      <td className={td}>
                        <button onClick={() => setOpen(open === d.doc_id ? null : d.doc_id)} className="flex flex-wrap gap-1">
                          {d.security_warning_count > 0 && <Badge tone="amber">{d.security_warning_count} flagged</Badge>}
                          {d.assertions_blocked > 0 && <Badge tone="stone">{d.assertions_blocked} assertions inert</Badge>}
                          {d.warning_count === 0 && <span className="text-xs text-zinc-400">none</span>}
                          {d.warning_count > 0 && d.security_warning_count === 0 && d.assertions_blocked === 0 && <Badge>{d.warning_count} notes</Badge>}
                        </button>
                      </td>
                      <td className={td}>
                        <div className="flex justify-end gap-2 whitespace-nowrap">
                          <Button variant="ghost" onClick={() => onInspect(d.doc_id)}>Inspect</Button>
                          <a className="rounded-md border border-zinc-200 bg-white px-3 py-1.5 text-sm font-medium text-zinc-700 hover:bg-zinc-50" href={api.exportUrl(d.doc_id)}>.og</a>
                          <Button variant="ghost" onClick={() => remove(d.doc_id)}>Delete</Button>
                        </div>
                      </td>
                    </tr>
                    {open === d.doc_id && d.warnings.length > 0 && (
                      <tr className="bg-stone-50">
                        <td colSpan={9} className="px-3 py-3">
                          <ul className="space-y-1.5">
                            {d.warnings.map((w, i) => (
                              <li key={i} className="text-xs text-zinc-700">
                                <Badge tone={w.severity === "high" ? "red" : w.severity === "medium" ? "amber" : "zinc"}>{w.type}</Badge>{" "}
                                {w.message}
                                {w.node_id && <span className="font-mono text-zinc-500"> · {w.node_id}</span>}
                                {w.excerpt && <span className="font-mono text-zinc-500"> · “{w.excerpt}”</span>}
                              </li>
                            ))}
                          </ul>
                        </td>
                      </tr>
                    )}
                  </Fragment>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
}
