import { type FormEvent, useState } from "react";
import {
  type Analysis, type Dataset, type Experiment, type ExperimentRow, type Job, type Profile, type Report, type Run, type RunDetail, type Signal, type Version,
  call, nice, num, pct, post, useApi,
} from "./api";
import { Button, Card, Columns, Confusion, Intervals, Lines, Note, Num, Pick, Stat1, Table, Thumb } from "./ui";

const when = (s: string) => new Date(s.endsWith("Z") || s.includes("+") ? s : s + "Z").toLocaleString();
const short = (id: string | null) => <code>{id?.slice(0, 8) ?? "–"}</code>;

function useAction() {
  const [msg, set] = useState<{ text: string; bad?: boolean }>();
  const run = async (f: () => Promise<string>) => { try { set({ text: await f() }); } catch (e) { set({ text: (e as Error).message, bad: true }); } };
  return { run, view: msg && <p role="status" className={`text-sm ${msg.bad ? "text-bad" : "text-good"}`}>{msg.text}</p> };
}

// ---------------------------------------------------------------------------------------------- Overview
interface Overview { datasets: number; versions: number; experiments: number; evolution_rounds: number; benchmarks: number; latest: ExperimentRow | null; recent_runs: Run[] }
export function OverviewPage() {
  const { data: o, error } = useApi<Overview>("/api/overview", 5000);
  if (!o) return <Note error={error} />;
  return <>
    <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
      <Stat1 label="Datasets" value={o.datasets} /><Stat1 label="Dataset versions" value={o.versions} />
      <Stat1 label="Training experiments" value={o.experiments} /><Stat1 label="Evolution rounds" value={o.evolution_rounds} />
      <Stat1 label="Latest model, val macro-F1" value={pct(o.latest?.val_macro_f1)} />
    </div>
    <Card title="Recent evolution runs">
      {o.recent_runs.length ? <Table head={["Strategy", "Run", "Status", "Final size", "Test accuracy", "Test macro-F1", "Rollbacks", "Started"]}
        rows={o.recent_runs.map((r) => ({ key: r.id, cells: [nice(r.strategy), short(r.id), r.status, num(r.final?.train_size), pct(r.test?.accuracy), pct(r.test?.macro_f1), r.final?.rollbacks ?? "–", when(r.created)] }))} />
        : <Note>No evolution yet. Import a dataset in the Dataset explorer, then start one in the Evolution center.</Note>}
    </Card>
    <JobsCard />
  </>;
}

export function JobsCard() {
  const { data, error, reload } = useApi<Job[]>("/api/jobs?limit=10", 2000);
  const act = useAction();
  const progress = (j: Job) => {
    const p = j.progress;
    if (j.error) return <span className="text-bad">{j.error}</span>;
    if (p.steps) return `step ${p.step} of ${p.steps}, val macro-F1 ${pct(Number(p.val_macro_f1))}`;
    return p.total ? `${p.done} of ${p.total}: ${nice(String(p.variant))}, seed ${p.seed}` : "–";
  };
  return <Card title="Background jobs">
    {!data ? <Note error={error} /> : !data.length ? <Note>No jobs yet.</Note> :
      <Table head={["Job", "Status", "Progress", "Queued", ""]} rows={data.map((j) => ({ key: String(j.id), cells: [
        `${j.id} ${j.kind}`, j.status, progress(j), when(j.created),
        ["queued", "running"].includes(j.status) && <Button quiet onClick={() => act.run(async () => { await post(`/api/jobs/${j.id}/cancel`); await reload(); return "Cancelling"; })}>Cancel</Button>] }))} />}
    {act.view}
  </Card>;
}

function useDataset() {
  const { data, error, reload } = useApi<Dataset[]>("/api/datasets", 5000);
  const [name, setName] = useState("");
  const current = data?.find((d) => d.name === name) ?? data?.[0];
  const picker = data && data.length > 0 && <Pick label="Dataset" value={current?.name ?? ""} onChange={setName} options={data.map((d) => [d.name, d.name])} />;
  return { current, picker, error, empty: data?.length === 0, reload };
}

// ---------------------------------------------------------------------------------------------- Explorer
export function ExplorerPage() {
  const { current, picker, error, empty } = useDataset();
  const versions = useApi<Version[]>(current ? `/api/datasets/${current.name}/versions` : null, 10000);
  const [chosen, setChosen] = useState("");
  const vid = versions.data?.some((v) => v.id === chosen) ? chosen : current?.head_version;
  return <>
    <ImportCard />
    {!current ? <Note error={error}>{empty ? "No dataset yet. Import one above." : undefined}</Note> : <>
      <div className="flex flex-wrap gap-4">{picker}
        {versions.data && vid && <Pick label="Version" value={vid} onChange={setChosen} options={versions.data.map((v) => [v.id, `${v.id.slice(0, 8)}, ${v.kind}, ${num(v.train_size)} training samples${v.head ? " (head)" : ""}`])} />}
      </div>
      {vid && <VersionView key={vid} vid={vid} />}
    </>}
  </>;
}

function ImportCard() {
  const { data } = useApi<{ kind: string; ready: boolean; mb: number }[]>("/api/sources");
  const [kind, setKind] = useState("digits");
  const act = useAction();
  const source = data?.find((s) => s.kind === kind);
  const upload = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    const form = e.currentTarget;
    void act.run(async () => { const r = await call<{ job: number }>("/api/datasets/upload", { method: "POST", body: new FormData(form) }); form.reset(); return `Import queued as job ${r.job}`; });
  };
  return <Card title="Import a dataset">
    <div className="flex flex-wrap items-end gap-x-8 gap-y-4">
      <div className="flex flex-wrap items-end gap-3">
        <Pick label="Public dataset" value={kind} onChange={setKind} options={(data ?? []).map((s) => [s.kind, s.ready ? s.kind : `${s.kind} (not downloaded, ${s.mb} MB)`])} />
        <Button disabled={!source?.ready} onClick={() => act.run(async () => `Import queued as job ${(await post<{ job: number }>("/api/datasets/import", { kind })).job}`)}>Import</Button>
        {source && !source.ready && <span className="text-sm text-muted">Run <code>dg download {kind}</code> first.</span>}
      </div>
      <form onSubmit={upload} className="flex flex-wrap items-end gap-3">
        <label className="flex flex-col gap-1 text-sm text-muted">Zip of class folders<input name="file" type="file" accept=".zip" required className="max-w-60 text-ink" /></label>
        <label className="flex flex-col gap-1 text-sm text-muted">Name<input name="name" required pattern="[A-Za-z0-9_\-]{1,64}" className="w-36 rounded-md border border-line bg-surface px-2 py-1.5 text-ink" /></label>
        <Button type="submit" quiet>Upload</Button>
      </form>
    </div>{act.view}
  </Card>;
}

function VersionView({ vid }: { vid: string }) {
  const { data: p, error } = useApi<Profile>(`/api/versions/${vid}/profile`);
  const [split, setSplit] = useState("train"), [label, setLabel] = useState(""), [view, setView] = useState("all"), [page, setPage] = useState(0);
  const q = new URLSearchParams({ split, limit: "40", offset: String(page * 40) });
  if (label) q.set("label", label);
  if (view === "duplicates") q.set("duplicates", "true"); else if (view !== "all") q.set("origin", view);
  const samples = useApi<{ total: number; items: { sample_id: string; label: number; origin: string }[] }>(`/api/versions/${vid}/samples?${q}`);
  const act = useAction();
  if (!p) return <Note error={error} />;
  const kinds = Object.entries(Object.groupBy(p.issues, (i) => i.kind));
  const pager = (f: (v: string) => void) => (v: string) => { f(v); setPage(0); };
  return <>
    <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
      <Stat1 label="Training samples" value={num(p.distribution.train.reduce((a, b) => a + b, 0))} /><Stat1 label="Image size" value={p.shape.join("×")} />
      <Stat1 label="Exact duplicates" value={num(p.exact_duplicates)} /><Stat1 label="Largest / smallest class" value={num(p.imbalance_ratio, 1)} />
      <Stat1 label="Synthetic samples" value={num(p.origins.synthetic ?? 0)} />
    </div>
    <div className="grid gap-4 lg:grid-cols-2">
      <Card title="Training samples per class"><Columns x="name" data={p.distribution.train.map((n, i) => ({ name: p.classes[i], n }))} series={[{ key: "n", name: "Samples", color: "var(--c1)" }]} /></Card>
      <Card title="Problems found at import" action={<Button quiet onClick={() => act.run(async () => { await post(`/api/versions/${vid}/verify`); return "Checksums match"; })}>Verify checksums</Button>}>
        {act.view}{kinds.length ? <Table head={["Kind", "Count", "Example"]} rows={kinds.map(([k, v]) => ({ key: k, cells: [nice(k), v!.length, `${v![0].name}: ${v![0].detail}`] }))} />
          : <Note>No corrupted, blank, conflicting or leaking files were found in the source.</Note>}
      </Card>
    </div>
    <Card title="Samples">
      <div className="mb-4 flex flex-wrap items-end gap-3">
        <Pick label="Split" value={split} onChange={pager(setSplit)} options={[["train", "Training"], ["probe", "Probe"], ["val", "Validation"], ["test", "Test"]]} />
        <Pick label="Class" value={label} onChange={pager(setLabel)} options={[["", "All classes"], ...p.classes.map((c, i): [string, string] => [String(i), c])]} />
        <Pick label="Show" value={view} onChange={pager(setView)} options={[["all", "All samples"], ["duplicates", "Exact duplicates"], ["synthetic", "Synthetic only"]]} />
      </div>
      {!samples.data ? <Note error={samples.error} /> : !samples.data.total ? <Note>No samples match.</Note> : <>
        <div className="flex flex-wrap gap-3">{samples.data.items.map((s) => <Thumb key={s.sample_id} version={vid} id={s.sample_id} title={`${s.sample_id}, ${s.origin}`}>{p.classes[s.label]}</Thumb>)}</div>
        <Pager page={page} set={setPage} total={samples.data.total} size={40} /></>}
    </Card>
  </>;
}

const Pager = ({ page, set, total, size }: { page: number; set: (n: number) => void; total: number; size: number }) => (
  <div className="mt-4 flex items-center gap-3 text-sm">
    <Button quiet disabled={!page} onClick={() => set(page - 1)}>Previous</Button>
    <span>{num(page * size + 1)} to {num(Math.min(total, (page + 1) * size))} of {num(total)}</span>
    <Button quiet disabled={(page + 1) * size >= total} onClick={() => set(page + 1)}>Next</Button>
  </div>
);

// ---------------------------------------------------------------------------------------------- Intelligence
const MEANING: Record<string, string> = {
  uncertainty: "How unsure the model is", difficulty: "How far the label is from winning", diversity: "How poorly this region is covered so far",
  redundancy: "How close it is to a sample already taken", noise: "How likely the label is wrong", rarity: "How underrepresented the class is",
};
function useRun() {
  const { data, error } = useApi<Run[]>("/api/evolutions?limit=200", 10000);
  const usable = data?.filter((r) => !["random", "class_balanced", "full"].includes(r.strategy));
  const [id, setId] = useState("");
  const run = usable?.find((r) => r.id === id) ?? usable?.[0];
  const detail = useApi<RunDetail>(run ? `/api/evolutions/${run.id}` : null);
  const names = useApi<{ dataset: string }>(run ? `/api/versions/${run.root}` : null);
  const [n, setN] = useState(0);
  const rounds = detail.data?.rounds.filter((r) => r.round > 0) ?? [];
  const round = rounds.find((r) => r.round === n) ?? rounds.at(-1);
  const picker = usable && run && <div className="flex flex-wrap gap-4">
    <Pick label="Evolution run" value={run.id} onChange={setId} options={usable.map((r) => [r.id, `${nice(r.strategy)}, ${r.id.slice(0, 8)}, ${when(r.created)}`])} />
    {round && <Pick label="Round" value={String(round.round)} onChange={(v) => setN(Number(v))} options={rounds.map((r) => [String(r.round), `Round ${r.round}`])} />}
    {names.data && <div className="flex flex-col gap-1 text-sm text-muted">Dataset<span className="py-1.5 text-ink">{names.data.dataset}</span></div>}
  </div>;
  return { run, round, picker, error, none: usable?.length === 0 };
}
export function IntelligencePage() {
  const { run, round, picker, error, none } = useRun();
  const a = useApi<Analysis>(run && round ? `/api/evolutions/${run.id}/rounds/${round.round}/analysis` : null);
  if (!run || !round) return <Note error={error}>{none ? "Signals appear here after an ADEA, uncertainty or diversity run finishes a round." : undefined}</Note>;
  return <>{picker}
    {!a.data ? <Note error={a.error} /> : <>
      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
        {["uncertainty", "difficulty", "diversity", "redundancy", "noise", "rarity"].filter((k) => a.data!.histograms[k]).map((k) => {
          const h = a.data!.histograms[k];
          return <Card key={k} title={nice(k)} note={`${MEANING[k]}, from 0 to 1. Number of samples.`}>
            <Columns stacked height={200} x="x" data={h.other.map((o, i) => ({ x: h.edges[i].toFixed(2), other: o, selected: h.selected[i] }))}
              series={[{ key: "selected", name: "Selected", color: "var(--c1)" }, { key: "other", name: "Not selected", color: "var(--c2)" }]} /></Card>;
        })}
      </div>
      <Card title="Feature-space coverage" note="The largest clusters of the training pool. A cluster with few samples in the dataset is poorly covered.">
        <Columns stacked x="cluster" data={a.data.clusters.map((c) => ({ cluster: `#${c.cluster}`, have: c.in_dataset, picked: c.selected, left: c.pool - c.in_dataset - c.selected }))}
          series={[{ key: "have", name: "Already in dataset", color: "var(--c1)" }, { key: "picked", name: "Selected this round", color: "var(--c2)" }, { key: "left", name: "Left out", color: "var(--c3)" }]} />
      </Card></>}
    <SampleReview key={`${run.id}-${round.round}`} title="Label-noise candidates" run={run} round={round.round} reason="possible label noise" sort="noise" />
  </>;
}

function SampleReview({ title, run, round, reason, sort }: { title: string; run: Run; round: number; reason: string; sort: string }) {
  const [page, setPage] = useState(0);
  const { data: v } = useApi<{ classes: string[] }>(`/api/versions/${run.root}`);
  const { data, error } = useApi<{ total: number; items: Signal[] }>(`/api/evolutions/${run.id}/rounds/${round}/samples?${new URLSearchParams({ reason, sort, limit: "24", offset: String(page * 24) })}`);
  return <Card title={title}>
    {!data || !v ? <Note error={error} /> : !data.total ? <Note>None in this round.</Note> : <>
      <div className="flex flex-wrap gap-3">{data.items.map((s) => (
        <Thumb key={s.sample_id} version={run.root} id={s.sample_id} title={`${s.sample_id}. Noise ${s.noise.toFixed(2)}, uncertainty ${s.uncertainty.toFixed(2)}${s.utility != null ? `, utility ${s.utility.toFixed(3)}` : ""}`}>
          Label: {v.classes[s.label]}<br /><span className="text-muted">Model: {v.classes[s.pred]}<br />Noise {s.noise.toFixed(2)}</span></Thumb>))}</div>
      <Pager page={page} set={setPage} total={data.total} size={24} /></>}
  </Card>;
}

// ---------------------------------------------------------------------------------------------- Evolution
export function EvolutionPage() {
  const { current, picker, error, empty, reload } = useDataset();
  const runs = useApi<Run[]>(current ? `/api/evolutions?dataset=${current.name}` : null, 4000);
  const versions = useApi<Version[]>(current ? `/api/datasets/${current.name}/versions` : null, 4000);
  const [id, setId] = useState("");
  const run = runs.data?.find((r) => r.id === id) ?? runs.data?.[0];
  const act = useAction();
  if (!current) return <Note error={error}>{empty ? "Import a dataset first, in the Dataset explorer." : undefined}</Note>;
  return <>{picker}
    <StartCard key={current.name} dataset={current.name} />
    <Card title="Runs">{!runs.data ? <Note error={runs.error} /> : !runs.data.length ? <Note>No runs for this dataset yet.</Note> :
      <Table active={run?.id} onRow={setId} head={["Run", "Strategy", "Status", "Final size", "Test macro-F1", "Rollbacks", "Stopped because"]}
        rows={runs.data.map((r) => ({ key: r.id, cells: [short(r.id), nice(r.strategy), r.status, num(r.final?.train_size), pct(r.test?.macro_f1), r.final?.rollbacks ?? "–", r.stop_reason ?? "–"] }))} />}</Card>
    {run && <RunView key={run.id} run={run} />}
    {versions.data && versions.data.length > 1 && <Compare key={current.name} versions={versions.data} />}
    <Card title="Versions" note="Rolling back moves the head to another version. Nothing is deleted.">
      {act.view}{!versions.data ? <Note error={versions.error} /> : <Table head={["Version", "Parent", "Kind", "Training samples", "Created", ""]} rows={versions.data.map((v) => ({ key: v.id, cells: [
        short(v.id), short(v.parent), v.kind, num(v.train_size), when(v.created), v.head ? <strong>Head</strong> :
          <Button quiet onClick={() => act.run(async () => { await post(`/api/datasets/${current.name}/rollback`, { version: v.id }); await Promise.all([versions.reload(), reload()]); return `Head is now ${v.id.slice(0, 8)}`; })}>Make head</Button>] }))} />}
    </Card>
  </>;
}

function StartCard({ dataset }: { dataset: string }) {
  const [c, set] = useState({ strategy: "adea", initial_size: 200, add_per_round: 100, rounds: 3, max_train_size: 0, time_budget_s: 0, steps: 60, width: 8, synthetic: true, rollback: true });
  const act = useAction();
  const n = (k: "initial_size" | "add_per_round" | "rounds" | "max_train_size" | "time_budget_s" | "steps" | "width", label: string, min = 0) =>
    <Num label={label} value={c[k]} min={min} onChange={(v) => set({ ...c, [k]: v })} />;
  const box = (k: "synthetic" | "rollback", label: string) =>
    <label className="flex items-center gap-2 py-1.5"><input type="checkbox" checked={c[k]} onChange={(e) => set({ ...c, [k]: e.target.checked })} />{label}</label>;
  const start = () => act.run(async () => {
    const config = { strategy: c.strategy, initial_size: c.initial_size, add_per_round: c.add_per_round, rounds: c.rounds, max_train_size: c.max_train_size, time_budget_s: c.time_budget_s,
      rollback: c.rollback, augment: { enabled: c.synthetic }, train: { steps: c.steps, width: c.width, batch_size: 32, eval_every: Math.max(1, Math.floor(c.steps / 3)), flip: false } };
    return `Evolution queued as job ${(await post<{ job: number }>("/api/evolutions", { dataset, config })).job}. Running the same settings again reuses the finished run.`;
  });
  return <Card title="Start evolution" action={<Button onClick={start}>Start</Button>}>
    <div className="flex flex-wrap items-end gap-4">
      <Pick label="Strategy" value={c.strategy} onChange={(v) => set({ ...c, strategy: v })} options={["adea", "random", "class_balanced", "uncertainty", "diversity", "clean_balanced"].map((s) => [s, nice(s)])} />
      {n("initial_size", "Starting samples", 2)}{n("add_per_round", "Added per round", 1)}{n("rounds", "Rounds")}{n("max_train_size", "Size limit (0: none)")}
      {n("time_budget_s", "Seconds (0: no limit)")}{n("steps", "Training steps", 1)}{n("width", "Model width", 4)}{box("synthetic", "Synthetic samples")}{box("rollback", "Roll back worse rounds")}
    </div>{act.view}
  </Card>;
}

function RunView({ run }: { run: Run }) {
  const { data: d, error } = useApi<RunDetail>(`/api/evolutions/${run.id}`, run.status === "running" ? 3000 : 0);
  const [reason, setReason] = useState("selected");
  if (!d) return <Note error={error} />;
  const last = d.rounds.filter((r) => r.round > 0).at(-1);
  const signals = !["random", "class_balanced", "full"].includes(d.strategy);
  return <>
    <div className="grid gap-4 lg:grid-cols-2">
      <Card title={`Validation macro-F1, run ${run.id.slice(0, 8)}`}><Lines x="size" xLabel="Training samples" format={(v) => pct(v)} data={d.rounds.map((r) => ({ size: r.train_size, f1: r.val_macro_f1 }))} series={[{ key: "f1", name: "Validation macro-F1", color: "var(--c1)" }]} /></Card>
      <Card title="Rounds"><Table head={["Round", "Outcome", "Size", "Added", "Removed", "Synthetic", "Val macro-F1"]} rows={d.rounds.map((r) => ({ key: String(r.round), cells: [
        r.round || "Start", r.accepted ? "Accepted" : <span className="text-bad">Rolled back</span>, num(r.train_size), num(r.added), num(r.pruned), num(r.synthetic), pct(r.val_macro_f1)] }))} />
        {last?.weights && <><h3 className="mt-4 mb-1 font-medium">ADEA weights, last round</h3><Table head={Object.keys(last.weights).map(nice)} rows={[{ key: "w", cells: Object.values(last.weights).map((w) => w.toFixed(3)) }]} /></>}
      </Card>
    </div>
    {signals && last && <>
      <Pick label="Review samples of the last round" value={reason} onChange={setReason} options={["selected", "lower utility", "redundant", "possible label noise", "removed: possible label noise", "not selected"].map((r) => [r, nice(r)])} />
      <SampleReview key={reason} title={nice(reason)} run={d} round={last.round} reason={reason} sort={reason.includes("noise") ? "noise" : d.strategy === "adea" ? "utility" : "uncertainty"} /></>}
  </>;
}

interface Diff { size_a: number; size_b: number; added: number; removed: number; kept: number; synthetic_added: number; classes: string[]; distribution_a: number[]; distribution_b: number[] }
function Compare({ versions }: { versions: Version[] }) {
  const [a, setA] = useState(versions[0].id), [b, setB] = useState(versions.find((v) => v.head)?.id ?? versions.at(-1)!.id);
  const { data: d, error } = useApi<Diff>(`/api/compare?a=${a}&b=${b}`);
  const options = versions.map((v): [string, string] => [v.id, `${v.id.slice(0, 8)}, ${v.kind}, ${num(v.train_size)}`]);
  return <Card title="Compare versions">
    <div className="mb-3 flex flex-wrap gap-4"><Pick label="From" value={a} onChange={setA} options={options} /><Pick label="To" value={b} onChange={setB} options={options} /></div>
    {!d ? <Note error={error} /> : <><p className="mb-2">{num(d.added)} added ({num(d.synthetic_added)} synthetic), {num(d.removed)} removed, {num(d.kept)} kept.</p>
      <Columns x="name" data={d.classes.map((c, i) => ({ name: c, a: d.distribution_a[i], b: d.distribution_b[i] }))} series={[{ key: "a", name: "From", color: "var(--c1)" }, { key: "b", name: "To", color: "var(--c2)" }]} /></>}
  </Card>;
}

// ---------------------------------------------------------------------------------------------- Experiments
export function ExperimentsPage() {
  const { data, error } = useApi<ExperimentRow[]>("/api/experiments?limit=200", 4000);
  const [id, setId] = useState(""), [other, setOther] = useState("");
  if (!data) return <Note error={error} />;
  if (!data.length) return <Note>No training runs yet.</Note>;
  const current = data.find((e) => e.id === id) ?? data[0];
  return <>
    <Card title="Experiment history"><div className="max-h-96 overflow-y-auto">
      <Table active={current.id} onRow={setId} head={["Experiment", "Status", "Model", "Training samples", "Val accuracy", "Val macro-F1", "Test macro-F1", "Seconds", "Started"]}
        rows={data.map((e) => ({ key: e.id, cells: [short(e.id), e.status, e.arch || "–", num(e.train_size), pct(e.val_accuracy), pct(e.val_macro_f1), pct(e.test_macro_f1), num(e.seconds), when(e.created)] }))} /></div></Card>
    <Pick label="Compare with" value={other} onChange={setOther} options={[["", "Nothing"], ...data.filter((e) => e.id !== current.id).map((e): [string, string] => [e.id, `${e.id.slice(0, 8)}, ${num(e.train_size)} samples, ${pct(e.val_macro_f1)}`])]} />
    <ExperimentView key={current.id + other} id={current.id} other={other} live={current.status === "running"} />
  </>;
}
function ExperimentView({ id, other, live }: { id: string; other: string; live: boolean }) {
  const { data: e, error } = useApi<Experiment>(`/api/experiments/${id}`, live ? 2000 : 0);
  const { data: o } = useApi<Experiment>(other ? `/api/experiments/${other}` : null);
  if (!e) return <Note error={error} />;
  const m = e.test ?? e.result?.val, r = e.result;
  const merged = (key: "val_accuracy" | "val_loss") => {
    const at = new Map<number, Record<string, number>>();
    e.history.forEach((h) => at.set(h.step, { step: h.step, a: h[key], t: h.train_loss }));
    o?.history.forEach((h) => at.set(h.step, { ...at.get(h.step), step: h.step, b: h[key] }));
    return [...at.values()].sort((x, y) => x.step - y.step);
  };
  const a = `${id.slice(0, 8)}`, b = o && { key: "b", name: o.id.slice(0, 8), color: "var(--c2)" };
  return <>
    <div className="grid gap-4 lg:grid-cols-2">
      <Card title="Validation accuracy"><Lines x="step" xLabel="Step" format={(v) => pct(v)} data={merged("val_accuracy")} series={[{ key: "a", name: a, color: "var(--c1)" }, ...(b ? [b] : [])]} /></Card>
      <Card title={o ? "Validation loss" : "Loss"}><Lines x="step" xLabel="Step" format={(v) => v.toFixed(2)} data={merged("val_loss")} series={[{ key: "a", name: o ? a : "Validation", color: "var(--c1)" }, b ?? { key: "t", name: "Training", color: "var(--c2)" }]} /></Card>
    </div>
    {r && m && <div className="grid gap-4 lg:grid-cols-2">
      <Card title={`Per-class metrics, ${e.test ? "test" : "validation"} split`} note={`${num(r.parameters)} parameters, ${num(r.resources.seconds, 1)} s, ${num(r.resources.cpu_percent)}% CPU, ${num(r.resources.peak_rss_mb)} MB peak memory.`}>
        <Table head={["Class", "Precision", "Recall", "F1", "Samples"]} rows={[...r.classes.map((c, i) => ({ key: c, cells: [c, pct(m.precision[i]), pct(m.recall[i]), pct(m.f1[i]), num(m.support[i])] })),
          { key: "_", cells: [<strong key="m">Macro average</strong>, pct(m.macro_precision), pct(m.macro_recall), pct(m.macro_f1), ""] }]} /></Card>
      <Card title="Confusion matrix"><Confusion matrix={m.confusion} classes={r.classes} /></Card>
    </div>}
  </>;
}

// ---------------------------------------------------------------------------------------------- Benchmarks
const COLORS: Record<string, string> = { adea: "var(--c1)", random: "var(--c2)", uncertainty: "var(--c3)", class_balanced: "var(--c4)", diversity: "var(--c5)", clean_balanced: "var(--c6)" };
export function BenchmarkPage() {
  const list = useApi<{ name: string; dataset: string; complete: boolean }[]>("/api/benchmarks", 10000);
  const [name, setName] = useState("");
  const current = list.data?.find((b) => b.name === name) ?? list.data?.[0];
  const { data: r, error } = useApi<Report>(current ? `/api/benchmarks/${current.name}` : null);
  if (!current) return <Note error={list.error}>{list.data ? <>No benchmark yet. Run <code>dg benchmark configs/benchmark-digits.yaml</code>.</> : undefined}</Note>;
  const picker = <div className="flex flex-wrap items-end gap-4"><Pick label="Benchmark" value={current.name} onChange={setName} options={list.data!.map((b) => [b.name, `${b.name} (${b.dataset})`])} />
    <a className="rounded-md border border-line px-3 py-1.5 font-medium" href={`/api/benchmarks/${current.name}/report`}>Download report</a></div>;
  if (!r) return <>{picker}<Note error={error} /></>;
  const names = Object.keys(r.table), main = names.filter((n) => !n.startsWith("adea_"));
  const diffs = names.filter((n) => n !== "adea" && r.paired[`adea|${n}`]);
  const curves = main.filter((n) => COLORS[n]);
  const points = (r.cells.find((c) => c.variant === "adea")?.size_curve ?? []).map((_, i) => {
    const row: Record<string, number> = { round: i };
    for (const n of curves) { const v = r.cells.filter((c) => c.variant === n && c.val_curve[i] != null).map((c) => c.val_curve[i]); if (v.length) row[n] = v.reduce((a, b) => a + b, 0) / v.length; }
    return row;
  });
  const pp = (v: number) => `${v > 0 ? "+" : ""}${(v * 100).toFixed(2)}`;
  const s = (n: string, k: string, f: (x: number) => string) => { const x = r.table[n][k]; return x ? `${f(x.mean)}${x.std != null ? ` ± ${f(x.std)}` : ""}` : "–"; };
  return <>{picker}
    {!r.complete && <p role="status" className="text-bad">This benchmark is not complete. The figures cover only the runs that have finished.</p>}
    <div className="grid gap-4 lg:grid-cols-2">
      <Card title="Test macro-F1 by strategy" note={r.config.seeds.length > 1 ? `Mean and 95% confidence interval over ${r.config.seeds.length} seeds.` : "One seed only, so there is no confidence interval."}><Intervals rows={main.map((n) => ({ name: nice(n), stat: r.table[n].test_macro_f1, strong: n === "adea" }))} format={(v) => pct(v)} /></Card>
      {curves.length > 0 && <Card title="Validation macro-F1 by round" note="Mean over seeds. All strategies start from the same samples."><Lines x="round" xLabel="Round" format={(v) => pct(v)} data={points} series={curves.map((n) => ({ key: n, name: nice(n), color: COLORS[n] }))} /></Card>}
    </div>
    {diffs.length > 0 && <Card title="ADEA compared with each variant" note="Difference in test macro-F1, in percentage points, paired by seed, with a 95% confidence interval. Right of the line: ADEA is better. An interval that crosses the line shows no clear difference.">
      <Intervals zero rows={diffs.map((n) => ({ name: nice(n), stat: r.paired[`adea|${n}`].test_macro_f1, strong: main.includes(n) }))} format={pp} /></Card>}
    <Card title="Quality and cost" note="Mean ± standard deviation over seeds.">
      <Table head={["Variant", "Accuracy %", "Macro-F1 %", "Worst class recall %", "Samples", "Wrong labels %", "Duplicates %", "Training CPU s", "Selection CPU s", "CPU %", "Peak MB"]}
        rows={names.map((n) => ({ key: n, cells: [nice(n), ...["test_accuracy", "test_macro_f1", "worst_class_recall"].map((k) => s(n, k, (v) => (v * 100).toFixed(1))), num(r.table[n].train_size.mean),
          ...["noise_in_set", "duplicate_rate"].map((k) => s(n, k, (v) => (v * 100).toFixed(1))), ...["train_cpu_seconds", "select_cpu_seconds", "cpu_percent", "peak_rss_mb"].map((k) => num(r.table[n][k]?.mean, k === "select_cpu_seconds" ? 1 : 0))] }))} /></Card>
    <Card title="Recall per class" note="Mean over seeds, in percent."><Table head={["Variant", ...r.classes]} rows={names.map((n) => { const c = r.cells.filter((x) => x.variant === n); return { key: n, cells: [nice(n), ...r.classes.map((_, i) => (c.reduce((a, x) => a + x.recall[i], 0) / c.length * 100).toFixed(0))] }; })} /></Card>
  </>;
}
