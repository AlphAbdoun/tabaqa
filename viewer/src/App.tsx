import { useCallback, useEffect, useState } from "react";
import * as api from "./api";
import type { Health, LithologyClass, ModelName, Prediction } from "./api";
import { Overview } from "./components/Overview";
import { Column, Intervals, Readout, Summary } from "./components/Side";
import { Tracks } from "./components/Tracks";
import { clampWindow, type Range } from "./scale";

const MODELS: { value: ModelName; label: string }[] = [
  { value: "ensemble", label: "Ensemble" },
  { value: "sequence", label: "Sequence model" },
  { value: "boosting", label: "Gradient boosting" },
];

export function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [classes, setClasses] = useState<LithologyClass[]>([]);
  const [file, setFile] = useState<File | null>(null);
  const [model, setModel] = useState<ModelName>("ensemble");
  const [data, setData] = useState<Prediction | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [view, setView] = useState<Range>([0, 100]);
  const [hover, setHover] = useState<number | null>(null);
  const [dropping, setDropping] = useState(false);

  useEffect(() => {
    api.health().then(setHealth, () => setHealth(null));
    api.classes().then(setClasses, (e: Error) => setError(e.message));
  }, []);

  useEffect(() => {
    if (!file) return;
    const controller = new AbortController();
    setBusy(true);
    setError(null);
    api
      .predict(file, model, controller.signal)
      .then((result) => {
        setData((previous) => {
          const limits: Range = [result.top, result.base];
          if (previous?.well !== result.well) {
            const first = result.curves.GR?.findIndex((v) => v !== null) ?? 0;
            const start = result.depth[Math.max(0, first)] ?? result.top;
            setView(clampWindow([start, start + 400], limits));
          }
          return result;
        });
      })
      .catch((e: Error) => {
        if (e.name !== "AbortError") setError(e.message);
      })
      .finally(() => setBusy(false));
    return () => controller.abort();
  }, [file, model]);

  const choose = useCallback((files: FileList | null) => {
    const picked = files?.[0];
    if (picked) setFile(picked);
  }, []);

  const limits: Range | null = data ? [data.top, data.base] : null;
  const top = data?.top;
  const bottom = data?.base;
  const setWindow = useCallback(
    (next: Range) => {
      if (top !== undefined && bottom !== undefined) setView(clampWindow(next, [top, bottom]));
    },
    [top, bottom],
  );
  const focus = hover ?? (data ? Math.min(data.depth.length - 1, data.depth.findIndex((d) => d >= (view[0] + view[1]) / 2)) : 0);

  return (
    <div
      className={`app${dropping ? " dropping" : ""}`}
      onDragOver={(event) => {
        event.preventDefault();
        setDropping(true);
      }}
      onDragLeave={() => setDropping(false)}
      onDrop={(event) => {
        event.preventDefault();
        setDropping(false);
        choose(event.dataTransfer.files);
      }}
    >
      <header>
        <div className="brand">
          <div className="logo" aria-hidden>
            <span />
            <span />
            <span />
          </div>
          <div>
            <h1>Tabaqa</h1>
            <p className="muted">Lithology from well logs, with a confidence at every depth</p>
          </div>
        </div>
        <div className="controls">
          <span className={`status ${health ? "up" : "down"}`}>{health ? `Service ${health.version}` : "Service offline"}</span>
          <select value={model} onChange={(e) => setModel(e.target.value as ModelName)} aria-label="Model">
            {MODELS.map((m) => (
              <option key={m.value} value={m.value}>
                {m.label}
              </option>
            ))}
          </select>
          <label className="button primary">
            Open LAS file
            <input type="file" accept=".las,.LAS" hidden onChange={(e) => choose(e.target.files)} />
          </label>
          {file && data && (
            <>
              <button onClick={() => api.download(file, model, "csv").catch((e: Error) => setError(e.message))}>CSV</button>
              <button onClick={() => api.download(file, model, "las").catch((e: Error) => setError(e.message))}>LAS</button>
            </>
          )}
        </div>
      </header>

      {error && <div className="error">{error}</div>}

      {!data ? (
        <label className="empty">
          <input type="file" accept=".las,.LAS" hidden onChange={(e) => choose(e.target.files)} />
          <strong>{busy ? "Reading the well…" : "Drop a LAS file here, or click to choose one"}</strong>
          <span className="muted">
            Gamma ray is required. Density, neutron, sonic, photoelectric and resistivity curves are used when present,
            under their common names, in metres or feet.
          </span>
        </label>
      ) : (
        <main>
          <div className="log-panel panel">
            <div className="log-toolbar">
              <span className="muted">
                Showing <span className="mono">{view[0].toFixed(0)} to {view[1].toFixed(0)} m</span>. Scroll to zoom,
                drag to move.
              </span>
              <div className="zoom">
                {[100, 400, 1000].map((span) => (
                  <button
                    key={span}
                    onClick={() => {
                      const centre = (view[0] + view[1]) / 2;
                      setWindow([centre - span / 2, centre + span / 2]);
                    }}
                  >
                    {span} m
                  </button>
                ))}
                <button onClick={() => limits && setWindow(limits)}>Whole well</button>
              </div>
              {busy && <span className="muted">Updating…</span>}
            </div>
            <div className="log-body">
              <Tracks
                data={data}
                classes={classes}
                view={view}
                limits={limits ?? [0, 1]}
                onView={setWindow}
                hover={hover}
                onHover={setHover}
              />
              <Overview data={data} classes={classes} view={view} limits={limits ?? [0, 1]} onView={setWindow} />
            </div>
          </div>
          <aside>
            <Summary data={data} />
            {focus >= 0 && <Readout data={data} classes={classes} index={focus} />}
            <Column data={data} classes={classes} />
            <Intervals data={data} classes={classes} onJump={setWindow} />
          </aside>
        </main>
      )}
    </div>
  );
}
