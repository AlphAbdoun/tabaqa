import type { LithologyClass, Prediction } from "../api";
import { thickness, type Range } from "../scale";

const CURVE_ROWS: [string, string, number][] = [
  ["GR", "gAPI", 1],
  ["RDEP", "ohm.m", 2],
  ["RHOB", "g/cm3", 3],
  ["NPHI", "v/v", 3],
  ["DTC", "us/ft", 1],
  ["PEF", "b/e", 2],
];

export function Summary({ data }: { data: Prediction }) {
  const mean = data.confidence.reduce((a, b) => a + b, 0) / Math.max(1, data.confidence.length);
  return (
    <section className="panel">
      <h2>{data.well}</h2>
      <dl className="facts">
        <dt>Logged interval</dt>
        <dd className="mono">
          {data.top.toFixed(1)} to {data.base.toFixed(1)} m
        </dd>
        <dt>Samples</dt>
        <dd className="mono">{data.samples.toLocaleString("en")}</dd>
        <dt>Mean confidence</dt>
        <dd className="mono">{(mean * 100).toFixed(0)}%</dd>
        <dt>Curves read</dt>
        <dd>{Object.keys(data.curves_found).filter((c) => !c.startsWith("FORCE")).join(", ")}</dd>
      </dl>
      {data.comparison && (
        <div className="comparison">
          <div>
            <span className="big">{(data.comparison.accuracy * 100).toFixed(1)}%</span>
            <span className="muted">agree with the file's lithology</span>
          </div>
          {data.comparison.penalty_score !== undefined && (
            <div>
              <span className="big">{data.comparison.penalty_score.toFixed(3)}</span>
              <span className="muted">FORCE penalty score</span>
            </div>
          )}
        </div>
      )}
      {data.notes.length > 0 && (
        <ul className="notes">
          {data.notes.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      )}
    </section>
  );
}

export function Readout({ data, classes, index }: { data: Prediction; classes: LithologyClass[]; index: number }) {
  const probabilities = data.probabilities?.[index] ?? [];
  const ranked = probabilities
    .map((p, i) => ({ p, cls: classes[i] }))
    .filter((r) => r.cls)
    .sort((a, b) => b.p - a.p)
    .slice(0, 4);
  const label = data.labels?.[index];
  const labelled = label === undefined || label === null ? null : classes.find((c) => c.code === label);
  return (
    <section className="panel">
      <h2>
        At <span className="mono">{data.depth[index]?.toFixed(2)} m</span>
      </h2>
      <div className="readings">
        {CURVE_ROWS.map(([curve, unit, digits]) => {
          const value = data.curves[curve as keyof Prediction["curves"]]?.[index];
          return (
            <div key={curve}>
              <span className="muted">{curve}</span>
              <span className="mono">{value === null || value === undefined ? "n/a" : `${value.toFixed(digits)} ${unit}`}</span>
            </div>
          );
        })}
      </div>
      <h3>Class probabilities</h3>
      {ranked.map(({ p, cls }) => (
        <div className="prob" key={cls?.name}>
          <span className="swatch" style={{ background: cls?.colour }} />
          <span className="prob-name">{cls?.name}</span>
          <span className="prob-bar">
            <span style={{ width: `${p * 100}%`, background: cls?.colour }} />
          </span>
          <span className="mono">{(p * 100).toFixed(0)}%</span>
        </div>
      ))}
      {labelled && (
        <p className="muted pad-top">
          File says <strong>{labelled.name}</strong>
        </p>
      )}
    </section>
  );
}

export function Column({ data, classes }: { data: Prediction; classes: LithologyClass[] }) {
  const metres = thickness(data.depth, data.class, classes.length);
  const total = metres.reduce((a, b) => a + b, 0) || 1;
  const shown = classes.map((cls) => ({ cls, m: metres[cls.index] ?? 0 })).filter((r) => r.m > 0).sort((a, b) => b.m - a.m);
  return (
    <section className="panel">
      <h2>Predicted column</h2>
      <div className="stack">
        {shown.map(({ cls, m }) => (
          <span key={cls.name} style={{ width: `${(m / total) * 100}%`, background: cls.colour }} title={cls.name} />
        ))}
      </div>
      <div className="legend">
        {shown.map(({ cls, m }) => (
          <div key={cls.name}>
            <span className="swatch" style={{ background: cls.colour }} />
            <span>{cls.name}</span>
            <span className="mono muted">
              {m.toFixed(0)} m · {((m / total) * 100).toFixed(0)}%
            </span>
          </div>
        ))}
      </div>
    </section>
  );
}

export function Intervals({ data, classes, onJump }: { data: Prediction; classes: LithologyClass[]; onJump: (view: Range) => void }) {
  const colour = new Map(classes.map((c) => [c.code, c.colour]));
  return (
    <section className="panel intervals">
      <h2>
        Intervals <span className="muted">{data.intervals.length}</span>
      </h2>
      <table>
        <thead>
          <tr>
            <th>Top</th>
            <th>Base</th>
            <th>Lithology</th>
            <th>Conf.</th>
          </tr>
        </thead>
        <tbody>
          {data.intervals.map((row) => (
            <tr
              key={row.top}
              onClick={() => {
                const pad = Math.max(10, (row.base - row.top) * 0.5);
                onJump([row.top - pad, row.base + pad]);
              }}
            >
              <td className="mono">{row.top.toFixed(1)}</td>
              <td className="mono">{row.base.toFixed(1)}</td>
              <td>
                <span className="swatch" style={{ background: colour.get(row.code) }} />
                {row.lithology}
              </td>
              <td className="mono">{(row.confidence * 100).toFixed(0)}%</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
