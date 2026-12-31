import { useCallback, useEffect, useRef, useState } from "react";

export interface Dataset { id: number; name: string; source: string; root_version: string; head_version: string }
export interface Version { id: string; parent: string | null; kind: string; train_size: number; counts: Record<string, number>; created: string; head: boolean }
export interface Profile {
  classes: string[]; shape: number[]; counts: Record<string, number>; distribution: Record<string, number[]>; origins: Record<string, number>;
  exact_duplicates: number; duplicate_groups: number; imbalance_ratio: number; class_balance: number; issues: { name: string; kind: string; detail: string }[];
}
export interface Point { step: number; train_loss: number; val_loss: number; val_accuracy: number; val_macro_f1: number }
export interface Metrics { accuracy: number; macro_f1: number; macro_precision: number; macro_recall: number; precision: number[]; recall: number[]; f1: number[]; support: number[]; confusion: number[][] }
export interface ExperimentRow { id: string; version: string; status: string; arch: string; val_macro_f1: number | null; val_accuracy: number | null; test_macro_f1: number | null; train_size: number | null; seconds: number | null; created: string }
export interface Experiment extends ExperimentRow {
  history: Point[]; test: Metrics | null;
  result: null | { val: Metrics; classes: string[]; config: Record<string, unknown>; parameters: number; train_size: number; resources: { seconds: number; cpu_percent: number; peak_rss_mb: number } };
}
export interface Round {
  round: number; version: string; base: string | null; accepted: boolean; train_size: number; val_macro_f1: number; val_accuracy: number; train_seconds: number;
  added?: number; pruned?: number; synthetic?: number; weights?: Record<string, number>; select_seconds?: number;
}
export interface Run { id: string; root: string; strategy: string; status: string; head: string | null; test: Metrics | null; stop_reason: string | null; created: string; final: { train_size: number; duplicate_rate: number; rollbacks: number } | null }
export interface RunDetail extends Run { rounds: Round[] }
export interface Hist { edges: number[]; selected: number[]; other: number[] }
export interface Analysis { pool: number; histograms: Record<string, Hist>; reasons: Record<string, number>; clusters: { cluster: number; pool: number; in_dataset: number; selected: number }[] }
export interface Signal { sample_id: string; label: number; pred: number; p_label: number; noise: number; uncertainty: number; utility?: number | null; reason: string }
export interface Stat { n: number; mean: number; std: number | null; ci_low: number | null; ci_high: number | null }
export interface Cell { variant: string; seed: number; val_curve: number[]; size_curve: number[]; recall: number[] }
export interface Report {
  name: string; dataset: string; complete: boolean; classes: string[]; cells: Cell[]; config: { seeds: number[] };
  table: Record<string, Record<string, Stat>>; paired: Record<string, Record<string, Stat>>;
}
export interface Job { id: number; kind: string; status: string; progress: Record<string, number | string>; error: string | null; created: string }

export async function call<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  if (!r.ok) {
    const d = (await r.json().catch(() => null))?.detail;
    throw new Error(Array.isArray(d) ? d.map((x) => `${x.loc?.slice(1).join(".")}: ${x.msg}`).join("; ") : d ?? `Request failed (${r.status})`);
  }
  return r.json();
}
export const post = <T,>(url: string, body: unknown = {}) =>
  call<T>(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

/** Load a URL, optionally polling. A null URL loads nothing. Late answers to an old URL are dropped. */
export function useApi<T>(url: string | null, every = 0) {
  const [state, set] = useState<{ url: string | null; data?: T; error?: string }>({ url });
  const current = useRef(url);
  current.current = url;
  const load = useCallback(async () => {
    if (!url) return;
    try {
      const data = await call<T>(url);
      if (current.current === url) set({ url, data });
    } catch (e) {
      if (current.current === url) set((s) => ({ url, data: s.url === url ? s.data : undefined, error: (e as Error).message }));
    }
  }, [url]);
  useEffect(() => {
    void load();
    if (!every) return;
    const t = setInterval(() => { if (!document.hidden) void load(); }, every);
    return () => clearInterval(t);
  }, [load, every]);
  const mine = state.url === url;
  return { data: mine ? state.data : undefined, error: mine ? state.error : undefined, reload: load };
}

export const pct = (x: number | null | undefined, d = 1) => (x == null ? "–" : `${(x * 100).toFixed(d)}%`);
export const num = (x: number | null | undefined, d = 0) => (x == null ? "–" : x.toLocaleString("en", { maximumFractionDigits: d, minimumFractionDigits: d }));
export const nice = (s: string) => s.replace(/^clean_balanced$/, "Noise filter + balanced").replace(/^adea_no_noise$/, "ADEA without noise signal").replace(/^adea_no_/, "ADEA without ").replace(/^adea_with_/, "ADEA with ").replace(/^adea$/, "ADEA").replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase());
