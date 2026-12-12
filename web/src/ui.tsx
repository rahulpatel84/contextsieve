import type { ReactNode } from "react";

export function Card({ title, children, right }: { title?: string; children: ReactNode; right?: ReactNode }) {
  return (
    <section className="rounded-lg border border-zinc-200 bg-white">
      {title && (
        <div className="flex items-center justify-between border-b border-zinc-200 px-4 py-2.5">
          <h2 className="text-sm font-medium text-zinc-900">{title}</h2>
          {right}
        </div>
      )}
      <div className="p-4">{children}</div>
    </section>
  );
}

export function Stat({ label, value, hint }: { label: string; value: ReactNode; hint?: string }) {
  return (
    <div className="rounded-lg border border-zinc-200 bg-white px-4 py-3">
      <div className="text-xs text-zinc-500">{label}</div>
      <div className="num mt-1 text-xl font-medium text-zinc-900">{value}</div>
      {hint && <div className="mt-0.5 text-xs text-zinc-400">{hint}</div>}
    </div>
  );
}

export function Badge({ children, tone = "zinc" }: { children: ReactNode; tone?: "zinc" | "amber" | "red" | "stone" }) {
  const tones: Record<string, string> = {
    zinc: "bg-zinc-100 text-zinc-700 border-zinc-200",
    stone: "bg-stone-100 text-stone-700 border-stone-200",
    amber: "bg-amber-50 text-amber-800 border-amber-200",
    red: "bg-red-50 text-red-700 border-red-200",
  };
  return <span className={"inline-flex items-center rounded border px-1.5 py-0.5 text-[11px] font-medium " + tones[tone]}>{children}</span>;
}

export function Button({ children, onClick, variant = "primary", disabled, type = "button" }: {
  children: ReactNode; onClick?: () => void; variant?: "primary" | "ghost"; disabled?: boolean; type?: "button" | "submit";
}) {
  const cls = variant === "primary"
    ? "bg-zinc-900 text-white hover:bg-zinc-800 disabled:bg-zinc-400"
    : "border border-zinc-200 bg-white text-zinc-700 hover:bg-zinc-50 disabled:text-zinc-300";
  return (
    <button type={type} disabled={disabled} onClick={onClick} className={"rounded-md px-3 py-1.5 text-sm font-medium transition-colors " + cls}>
      {children}
    </button>
  );
}

export function Toggle({ label, checked, onChange }: { label: string; checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className="flex cursor-pointer select-none items-center gap-2 text-sm text-zinc-700">
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} className="h-3.5 w-3.5 accent-zinc-800" />
      {label}
    </label>
  );
}

export function Segmented<T extends string>({ value, options, onChange }: { value: T; options: { value: T; label: string }[]; onChange: (v: T) => void }) {
  return (
    <div className="inline-flex rounded-md border border-zinc-200 bg-white p-0.5">
      {options.map((o) => (
        <button key={o.value} onClick={() => onChange(o.value)}
          className={"rounded px-2.5 py-1 text-xs font-medium " + (o.value === value ? "bg-zinc-900 text-white" : "text-zinc-600 hover:text-zinc-900")}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="rounded-md border border-dashed border-zinc-200 px-4 py-8 text-center text-sm text-zinc-500">{children}</div>;
}

export function ErrorNote({ error }: { error: string | null }) {
  if (!error) return null;
  return <div className="rounded-md border border-red-200 bg-red-50 px-3 py-2 text-sm text-red-700">{error}</div>;
}

export const th = "px-3 py-2 text-left text-xs font-medium text-zinc-500";
export const td = "px-3 py-2 text-sm text-zinc-800";
export const tdNum = "num px-3 py-2 text-right text-sm text-zinc-800";
export const thNum = "px-3 py-2 text-right text-xs font-medium text-zinc-500";
