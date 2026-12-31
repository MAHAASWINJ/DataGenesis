import type { ReactNode } from "react";
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { type Stat } from "./api";

export const Card = ({ title, note, children, action }: { title?: string; note?: string; children: ReactNode; action?: ReactNode }) => (
  <section className="min-w-0 rounded-lg border border-line bg-surface p-4">
    {title && <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2"><h2 className="text-base font-semibold">{title}</h2>{action}</div>}
    {note && <p className="-mt-2 mb-3 max-w-prose text-sm text-muted">{note}</p>}
    {children}
  </section>
);
export const Stat1 = ({ label, value }: { label: string; value: ReactNode }) => (
  <div className="rounded-lg border border-line bg-surface p-4"><div className="text-sm text-muted">{label}</div><div className="text-2xl font-semibold">{value}</div></div>
);
export const Note = ({ error, children }: { error?: string; children?: ReactNode }) =>
  error ? <p role="alert" className="text-bad">{error}</p> : <p className="text-muted">{children ?? "Loading…"}</p>;
export const Button = ({ children, onClick, disabled, quiet, type = "button" }: { children: ReactNode; onClick?: () => void; disabled?: boolean; quiet?: boolean; type?: "button" | "submit" }) => (
  <button type={type} onClick={onClick} disabled={disabled}
    className={`cursor-pointer rounded-md border px-3 py-1.5 font-medium disabled:cursor-default disabled:opacity-50 ${quiet ? "border-line" : "border-ink bg-ink text-surface"}`}>{children}</button>
);
export const Pick = ({ label, value, onChange, options }: { label: string; value: string; onChange: (v: string) => void; options: [string, string][] }) => (
  <label className="flex min-w-0 flex-col gap-1 text-sm text-muted">{label}
    <select value={value} onChange={(e) => onChange(e.target.value)} className="max-w-full rounded-md border border-line bg-surface px-2 py-1.5 text-ink">
      {options.map(([v, t]) => <option key={v} value={v}>{t}</option>)}
    </select></label>
);
export const Num = ({ label, value, onChange, min = 0, step = 1 }: { label: string; value: number; onChange: (v: number) => void; min?: number; step?: number }) => (
  <label className="flex flex-col gap-1 text-sm text-muted">{label}
    <input type="number" min={min} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} className="w-32 rounded-md border border-line bg-surface px-2 py-1.5 text-ink" /></label>
);

export function Table({ head, rows, onRow, active }: { head: string[]; rows: { key: string; cells: ReactNode[] }[]; onRow?: (key: string) => void; active?: string }) {
  return (
    <div className="overflow-x-auto"><table className="w-full border-collapse text-sm tabular-nums">
      <thead><tr>{head.map((h, i) => <th key={h} className={`border-b border-line px-2 py-1.5 font-medium text-muted ${i ? "text-right" : "text-left"}`}>{h}</th>)}</tr></thead>
      <tbody>{rows.map((r) => (
        <tr key={r.key} className={r.key === active ? "bg-page" : ""}>{r.cells.map((c, i) => (
          <td key={i} className={`border-b border-line px-2 py-1.5 ${i ? "text-right" : "text-left"}`}>
            {i === 0 && onRow ? <button className="cursor-pointer text-left underline decoration-line underline-offset-4 hover:decoration-ink" onClick={() => onRow(r.key)}>{c}</button> : c}
          </td>))}</tr>))}</tbody>
    </table></div>
  );
}

const axis = { stroke: "var(--line)", tick: { fill: "var(--muted)", fontSize: 12 }, tickLine: false } as const;
const tip = { contentStyle: { background: "var(--surface)", border: "1px solid var(--line)", borderRadius: 6 }, labelStyle: { color: "var(--ink)" }, itemStyle: { color: "var(--ink)" } };
const legendText = (v: string) => <span style={{ color: "var(--ink)" }}>{v}</span>;
export interface Series { key: string; name: string; color: string }

export function Lines({ data, x, series, format, xLabel }: { data: Record<string, number | undefined>[]; x: string; series: Series[]; format: (v: number) => string; xLabel?: string }) {
  return (
    <ResponsiveContainer width="100%" height={250}>
      <LineChart data={data} margin={{ top: 8, right: 16, bottom: xLabel ? 18 : 4, left: 4 }}>
        <CartesianGrid stroke="var(--line)" vertical={false} />
        <XAxis dataKey={x} type="number" allowDecimals={false} tickCount={Math.min(6, Math.max(2, data.length))} domain={["dataMin", "dataMax"]} {...axis} label={xLabel ? { value: xLabel, position: "bottom", offset: 2, fill: "var(--muted)", fontSize: 12 } : undefined} />
        <YAxis {...axis} axisLine={false} tickFormatter={format} width={52} domain={["auto", "auto"]} />
        <Tooltip {...tip} formatter={(v) => format(Number(v))} labelFormatter={(v) => `${xLabel ?? x}: ${v}`} />
        {series.length > 1 && <Legend verticalAlign="top" formatter={legendText} iconType="plainline" />}
        {series.map((s) => <Line key={s.key} dataKey={s.key} name={s.name} stroke={s.color} strokeWidth={2} dot={{ r: 4, fill: s.color, stroke: "var(--surface)", strokeWidth: 2 }} isAnimationActive={false} connectNulls />)}
      </LineChart>
    </ResponsiveContainer>
  );
}

export function Columns({ data, x, series, height = 240, stacked }: { data: Record<string, number | string>[]; x: string; series: Series[]; height?: number; stacked?: boolean }) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={data} margin={{ top: 8, right: 8, bottom: 4, left: 4 }} barGap={2}>
        <CartesianGrid stroke="var(--line)" vertical={false} />
        <XAxis dataKey={x} {...axis} interval="preserveStartEnd" />
        <YAxis {...axis} axisLine={false} width={48} />
        <Tooltip {...tip} cursor={{ fill: "var(--line)", opacity: 0.4 }} />
        {series.length > 1 && <Legend verticalAlign="top" formatter={legendText} />}
        {series.map((s, i) => <Bar key={s.key} dataKey={s.key} name={s.name} fill={s.color} maxBarSize={24} stackId={stacked ? "a" : undefined}
          stroke="var(--surface)" strokeWidth={stacked ? 1 : 0} radius={!stacked || i === series.length - 1 ? [4, 4, 0, 0] : 0} isAnimationActive={false} />)}
      </BarChart>
    </ResponsiveContainer>
  );
}

/** Mean and 95% confidence interval per row, on one shared scale. */
export function Intervals({ rows, format, zero }: { rows: { name: string; stat: Stat; strong?: boolean }[]; format: (v: number) => string; zero?: boolean }) {
  const all = rows.flatMap((r) => [r.stat.ci_low ?? r.stat.mean, r.stat.ci_high ?? r.stat.mean]).concat(zero ? [0] : []);
  const lo = Math.min(...all), hi = Math.max(...all), pad = (hi - lo) * 0.05 || 0.01;
  const at = (v: number) => `${((v - lo + pad) / (hi - lo + 2 * pad)) * 100}%`;
  return (
    <div className="grid grid-cols-[minmax(7rem,14rem)_1fr_auto] items-center gap-x-3 text-sm">
      {rows.map(({ name, stat, strong }) => (
        <div key={name} className="contents" title={`${name}: ${format(stat.mean)}${stat.ci_low != null ? `, 95% interval ${format(stat.ci_low)} to ${format(stat.ci_high!)}` : ""} (n=${stat.n})`}>
          <div className={strong ? "font-semibold" : ""}>{name}</div>
          <div className="relative h-8 border-b border-line">
            {zero && <div className="absolute inset-y-0 w-px bg-muted" style={{ left: at(0) }} />}
            {stat.ci_low != null && <div className="absolute top-1/2 h-0.5 -translate-y-1/2" style={{ left: at(stat.ci_low), right: `calc(100% - ${at(stat.ci_high!)})`, background: strong ? "var(--c1)" : "var(--muted)" }} />}
            <div className="absolute top-1/2 size-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full ring-2 ring-surface" style={{ left: at(stat.mean), background: strong ? "var(--c1)" : "var(--muted)" }} />
          </div>
          <div className={`text-right tabular-nums ${strong ? "font-semibold" : ""}`}>{format(stat.mean)}</div>
        </div>))}
    </div>
  );
}

export function Confusion({ matrix, classes }: { matrix: number[][]; classes: string[] }) {
  if (classes.length > 20) return <Note>The confusion matrix is shown for datasets with up to 20 classes.</Note>;
  return (
    <div className="overflow-x-auto"><table className="text-xs tabular-nums"><caption className="pb-1 text-left text-muted">Rows: true class. Columns: predicted class.</caption>
      <thead><tr><th />{classes.map((c) => <th key={c} className="max-w-14 truncate px-1 font-normal text-muted" title={c}>{c}</th>)}</tr></thead>
      <tbody>{matrix.map((r, i) => {
        const total = r.reduce((a, b) => a + b, 0) || 1;
        return <tr key={i}><th className="pr-2 text-right font-normal whitespace-nowrap text-muted">{classes[i]}</th>{r.map((v, j) => (
          <td key={j} title={`${classes[i]} predicted as ${classes[j]}: ${v}`} className="h-8 min-w-11 border-2 border-surface text-center"
            style={{ background: `color-mix(in srgb, var(--c1) ${Math.round((v / total) * 100)}%, var(--page))`, color: v / total > 0.55 ? "#fff" : "var(--ink)" }}>{v || ""}</td>))}</tr>;
      })}</tbody></table></div>
  );
}

export const Thumb = ({ version, id, title, children }: { version: string; id: string; title: string; children?: ReactNode }) => (
  <figure className="w-24 text-xs" title={title}>
    <img loading="lazy" width={96} height={96} alt={title} className="pix rounded border border-line bg-page" src={`/api/versions/${version}/images/${encodeURIComponent(id)}`} />
    <figcaption className="mt-1 leading-tight">{children}</figcaption>
  </figure>
);
