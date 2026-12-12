export type Warning = {
  type: string;
  severity: string;
  message: string;
  node_id?: string;
  field?: string;
  excerpt?: string;
  patterns?: string[];
};

export type Doc = {
  doc_id: string;
  title: string;
  filename: string;
  source_format: string;
  tokens: number;
  node_count: number;
  passage_count: number;
  edge_count: number;
  page_count: number | null;
  warnings: Warning[];
  warning_count: number;
  security_warning_count: number;
  assertions_blocked: number;
  parse_ms: number | null;
  index_ms: number | null;
  embed_model: string | null;
  created_at: string;
  meta: Record<string, unknown>;
  deduplicated?: boolean;
};

export type Citation = {
  doc_id: string;
  doc_title: string;
  node_id: string | null;
  passage_id: string | null;
  heading: string;
  heading_path: string[];
  page_start: number | null;
  page_end: number | null;
  line_start: number;
  line_end: number;
  char_start: number;
  char_end: number;
};

export type DocNode = {
  node_id: string;
  ordinal: number;
  heading: string;
  level: number;
  path: string[];
  node_type: string;
  text: string;
  tokens: number;
  scope: string;
  keywords: string[];
  parent_id: string | null;
  passage_count: number;
  assertions: { key: string; description: string; raw: string; assertion_blocked: boolean }[];
  citation: Citation;
};

export type Passage = {
  passage_id: string;
  node_id: string;
  ordinal: number;
  text: string;
  tokens: number;
  block_type: string;
  citation: Citation;
};

export type Edge = { src: string; dst: string; kind: string; evidence: string; explicit: boolean };

export type ResolveItem = {
  kind: "passage" | "node" | "document";
  unit_id: string;
  doc_id: string;
  node_id: string | null;
  heading: string;
  path: string[];
  role: string;
  score: number | null;
  text: string;
  tokens: number;
  citation: Citation;
};

export type ResolveMetrics = {
  tokens_delivered: number;
  whole_doc_tokens: number;
  reduction_pct: number;
  latency_ms: number;
  retrieval_ms: number;
  dedup_tokens_saved: number;
  already_delivered_ids: string[];
  fallback_reason: string | null;
  items_delivered: number;
  candidate_count: number;
  dense_used: boolean;
};

export type ResolveResponse = {
  query: string;
  mode: string;
  session_id: string | null;
  turn: number | null;
  packed_context: string;
  items: ResolveItem[];
  citations: Citation[];
  metrics: ResolveMetrics;
  cache: { canonical_order: string; prefix_hash: string };
  session: { turns: number; tokens_delivered: number; dedup_tokens_saved: number } | null;
};

export type SearchResult = {
  rank: number;
  unit_id: string;
  kind: string;
  doc_id: string;
  node_id: string;
  heading: string;
  path: string[];
  tokens: number;
  snippet: string;
  scores: { fused?: number; bm25?: number; bm25_rank?: number; dense?: number; dense_rank?: number; heading_overlap?: number };
  citation: Citation;
};

export type SearchResponse = { query: string; results: SearchResult[]; metrics: { latency_ms: number; candidate_count: number; dense_used: boolean } };

export type EndpointMetrics = {
  count: number;
  latency_p50_ms: number | null;
  latency_p95_ms: number | null;
  retrieval_p50_ms: number | null;
  retrieval_p95_ms: number | null;
  avg_reduction_pct: number | null;
  tokens_delivered_total: number;
  whole_doc_tokens_total: number;
  dedup_tokens_saved_total: number;
  fallbacks: Record<string, number>;
};

export type MetricsResponse = {
  queries_total: number;
  endpoints: Record<string, EndpointMetrics>;
  documents: { count: number; tokens: number; nodes: number; passages: number; avg_parse_ms: number | null; avg_index_ms: number | null };
  recent: { id: number; ts: string; endpoint: string; query: string; mode: string | null; latency_ms: number; tokens_delivered: number | null; reduction_pct: number | null; dedup_tokens_saved: number | null; fallback_reason: string | null }[];
  embedding: { model: string; enabled: boolean; error: string | null };
  storage: { journal_mode: string };
};

export type BenchmarksResponse = { status: "pending" | "ready"; message?: string; results: { file: string; data?: unknown; error?: string }[] };

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* ignore */
    }
    throw new Error(res.status + " " + detail);
  }
  return (await res.json()) as T;
}

const json = (body: unknown): RequestInit => ({
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  documents: () => req<{ documents: Doc[] }>("/api/documents"),
  upload: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return req<Doc>("/api/documents", { method: "POST", body: fd });
  },
  remove: (id: string) => req<{ deleted: string }>("/api/documents/" + encodeURIComponent(id), { method: "DELETE" }),
  nodes: (id: string) => req<{ nodes: DocNode[] }>("/api/documents/" + encodeURIComponent(id) + "/nodes"),
  passages: (id: string, nodeId: string) =>
    req<{ passages: Passage[] }>("/api/documents/" + encodeURIComponent(id) + "/passages?node_id=" + encodeURIComponent(nodeId)),
  edges: (id: string) => req<{ edges: Edge[] }>("/api/documents/" + encodeURIComponent(id) + "/edges"),
  exportUrl: (id: string) => "/api/documents/" + encodeURIComponent(id) + "/export.og",
  search: (body: Record<string, unknown>) => req<SearchResponse>("/api/search", json(body)),
  resolve: (body: Record<string, unknown>) => req<ResolveResponse>("/api/resolve", json(body)),
  deleteSession: (id: string) => fetch("/api/sessions/" + encodeURIComponent(id), { method: "DELETE" }),
  metrics: () => req<MetricsResponse>("/api/metrics"),
  benchmarks: () => req<BenchmarksResponse>("/api/benchmarks"),
};

export const fmt = (n: number | null | undefined, digits = 0) =>
  n === null || n === undefined ? "–" : n.toLocaleString("en-GB", { minimumFractionDigits: digits, maximumFractionDigits: digits });

export const cite = (c: Citation) => {
  const parts: string[] = [];
  if (c.page_start) parts.push("p." + c.page_start + (c.page_end && c.page_end !== c.page_start ? "–" + c.page_end : ""));
  parts.push("L" + c.line_start + "–" + c.line_end);
  parts.push("chars " + c.char_start + "–" + c.char_end);
  return parts.join(" · ");
};
