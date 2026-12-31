import { type ComponentType, StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import "./index.css";
import { BenchmarkPage, EvolutionPage, ExperimentsPage, ExplorerPage, IntelligencePage, OverviewPage } from "./pages";

const PAGES: [string, string, ComponentType][] = [
  ["overview", "Overview", OverviewPage], ["datasets", "Dataset explorer", ExplorerPage], ["intelligence", "Intelligence analysis", IntelligencePage],
  ["evolution", "Evolution center", EvolutionPage], ["experiments", "Experiment center", ExperimentsPage], ["benchmarks", "Research benchmarks", BenchmarkPage],
];

function App() {
  const [hash, setHash] = useState(location.hash.slice(1));
  useEffect(() => { const f = () => setHash(location.hash.slice(1)); addEventListener("hashchange", f); return () => removeEventListener("hashchange", f); }, []);
  const [id, title, Page] = PAGES.find(([k]) => k === hash) ?? PAGES[0];
  return (
    <div className="min-h-dvh lg:grid lg:grid-cols-[14rem_minmax(0,1fr)]">
      <nav aria-label="Sections" className="flex gap-1 overflow-x-auto border-b border-line bg-surface p-3 lg:sticky lg:top-0 lg:h-dvh lg:flex-col lg:border-r lg:border-b-0">
        <strong className="px-3 py-2 text-lg">DataGenesis</strong>
        {PAGES.map(([k, t]) => <a key={k} href={`#${k}`} aria-current={k === id ? "page" : undefined} className={`rounded-md px-3 py-2 whitespace-nowrap ${k === id ? "bg-page font-semibold" : "text-muted hover:text-ink"}`}>{t}</a>)}
      </nav>
      <main className="mx-auto flex w-full max-w-7xl min-w-0 flex-col gap-4 p-4 lg:p-6"><h1 className="text-2xl font-semibold">{title}</h1><Page key={id} /></main>
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<StrictMode><App /></StrictMode>);
