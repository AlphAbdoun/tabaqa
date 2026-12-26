import { useEffect, useMemo, useRef } from "react";
import type { CurveName, LithologyClass, Prediction } from "../api";
import { indexAt, linear, logarithmic, runs, segments, ticks, zoom, type Point, type Range } from "../scale";
import { PATTERN, Patterns } from "./Patterns";

export const HEADER = 72;
export const PLOT = 640;
const GAP = 6;

interface CurveSpec {
  curve: CurveName;
  label: string;
  unit: string;
  domain: Range;
  colour: string;
  log?: boolean;
  dash?: string;
  fill?: string;
  faint?: boolean;
}

type Track =
  | { kind: "depth"; width: number }
  | { kind: "curves"; width: number; title: string; curves: CurveSpec[]; log?: boolean }
  | { kind: "lithology"; width: number; title: string }
  | { kind: "confidence"; width: number }
  | { kind: "labels"; width: number };

const CURVE_TRACKS: Track[] = [
  {
    kind: "curves",
    width: 170,
    title: "Gamma ray",
    curves: [
      { curve: "GR", label: "GR", unit: "gAPI", domain: [0, 150], colour: "#15803d", fill: "rgba(202, 138, 4, 0.16)" },
      { curve: "CALI", label: "CALI", unit: "in", domain: [6, 26], colour: "#64748b", dash: "4 3" },
    ],
  },
  {
    kind: "curves",
    width: 170,
    title: "Resistivity",
    log: true,
    curves: [
      { curve: "RDEP", label: "RDEP", unit: "ohm.m", domain: [0.2, 2000], colour: "#b91c1c", log: true },
      { curve: "RMED", label: "RMED", unit: "ohm.m", domain: [0.2, 2000], colour: "#ea580c", log: true, dash: "4 3" },
    ],
  },
  {
    kind: "curves",
    width: 180,
    title: "Density and neutron",
    curves: [
      { curve: "RHOB", label: "RHOB", unit: "g/cm3", domain: [1.95, 2.95], colour: "#b91c1c" },
      { curve: "NPHI", label: "NPHI", unit: "v/v", domain: [0.45, -0.15], colour: "#1d4ed8", dash: "5 3" },
      { curve: "PEF", label: "PEF", unit: "b/e", domain: [0, 10], colour: "#a855f7", dash: "1 2", faint: true },
    ],
  },
  {
    kind: "curves",
    width: 140,
    title: "Sonic",
    curves: [{ curve: "DTC", label: "DTC", unit: "us/ft", domain: [140, 40], colour: "#7c3aed" }],
  },
];

function pathOf(points: Point[], x: (v: number) => number, y: (d: number) => number): string {
  return points.map(([d, v], i) => `${i ? "L" : "M"}${x(v).toFixed(1)} ${y(d).toFixed(1)}`).join("");
}

interface Props {
  data: Prediction;
  classes: LithologyClass[];
  view: Range;
  limits: Range;
  onView: (view: Range) => void;
  hover: number | null;
  onHover: (index: number | null) => void;
}

export function Tracks({ data, classes, view, limits, onView, hover, onHover }: Props) {
  const svg = useRef<SVGSVGElement>(null);
  const drag = useRef<{ y: number; view: Range } | null>(null);
  const latest = useRef({ view, limits, onView });
  latest.current = { view, limits, onView };

  const tracks = useMemo<Track[]>(() => {
    const out: Track[] = [{ kind: "depth", width: 58 }, ...CURVE_TRACKS];
    out.push({ kind: "lithology", width: 78, title: "Predicted" }, { kind: "confidence", width: 92 });
    if (data.labels) out.push({ kind: "labels", width: 78 });
    return out;
  }, [data.labels]);

  const width = tracks.reduce((sum, t) => sum + t.width + GAP, -GAP);
  const y = linear(view, [HEADER, HEADER + PLOT]);
  const depthAt = (clientY: number): number => {
    const box = svg.current?.getBoundingClientRect();
    const offset = box ? clientY - box.top - HEADER : 0;
    return view[0] + (Math.min(Math.max(offset, 0), PLOT) / PLOT) * (view[1] - view[0]);
  };

  useEffect(() => {
    const node = svg.current;
    if (!node) return;
    const wheel = (event: WheelEvent) => {
      event.preventDefault();
      const { view: current, limits: bounds, onView: set } = latest.current;
      const box = node.getBoundingClientRect();
      const share = Math.min(Math.max((event.clientY - box.top - HEADER) / PLOT, 0), 1);
      const centre = current[0] + share * (current[1] - current[0]);
      set(zoom(current, centre, 1.15 ** (event.deltaY / 100), bounds));
    };
    node.addEventListener("wheel", wheel, { passive: false });
    return () => node.removeEventListener("wheel", wheel);
  }, []);

  const classByCode = useMemo(() => new Map(classes.map((c) => [c.code, c.index])), [classes]);
  const labels = useMemo(
    () => data.labels?.map((code) => (code === null ? null : (classByCode.get(code) ?? null))),
    [data.labels, classByCode],
  );
  const mismatch = useMemo(
    () => labels?.map((label, i) => (label === null ? null : label === data.class[i] ? null : 1)),
    [labels, data.class],
  );

  const noGamma = useMemo(() => data.curves.GR?.map((v) => (v === null ? 1 : null)), [data.curves.GR]);

  const depthTicks = ticks(view, 10);
  let x0 = 0;
  const placed = tracks.map((track) => {
    const left = x0;
    x0 += track.width + GAP;
    return { track, left };
  });

  const column = (values: readonly (number | null)[], left: number, w: number, key: string) =>
    runs(data.depth, values, view).map((run, i) => {
      const cls = classes[run.value];
      const top = Math.max(y(run.top), HEADER);
      const h = Math.min(y(run.base), HEADER + PLOT) - top;
      if (!cls || h <= 0) return null;
      const pattern = PATTERN[cls.name];
      return (
        <g key={`${key}${i}`}>
          <rect x={left} y={top} width={w} height={h} fill={cls.colour} />
          {pattern && h > 3 && <rect x={left} y={top} width={w} height={h} fill={`url(#${pattern})`} />}
        </g>
      );
    });

  return (
    <svg
      ref={svg}
      className="tracks"
      width={width}
      height={HEADER + PLOT + 1}
      onPointerDown={(event) => {
        drag.current = { y: event.clientY, view };
        event.currentTarget.setPointerCapture(event.pointerId);
      }}
      onPointerMove={(event) => {
        if (drag.current) {
          const shift = ((drag.current.y - event.clientY) / PLOT) * (view[1] - view[0]);
          const [t, b] = drag.current.view;
          onView(zoom([t + shift, b + shift], t + shift, 1, limits));
        }
        onHover(indexAt(data.depth, depthAt(event.clientY)));
      }}
      onPointerUp={() => {
        drag.current = null;
      }}
      onPointerLeave={() => onHover(null)}
    >
      <Patterns />
      {placed.map(({ track, left }, ti) => {
        const right = left + track.width;
        const plotRect = <rect x={left} y={HEADER} width={track.width} height={PLOT} className="plot-bg" />;
        const clip = `clip-${ti}`;
        const grid = depthTicks.map((t) => (
          <line key={t} x1={left} x2={right} y1={y(t)} y2={y(t)} className="grid" />
        ));

        if (track.kind === "depth") {
          return (
            <g key={ti}>
              <text x={left + track.width / 2} y={30} className="track-title" textAnchor="middle">
                Depth
              </text>
              <text x={left + track.width / 2} y={46} className="scale" textAnchor="middle">
                MD, m
              </text>
              {depthTicks.map((t) => (
                <text key={t} x={right - 6} y={y(t) + 4} className="tick" textAnchor="end">
                  {t.toFixed(t % 1 ? 1 : 0)}
                </text>
              ))}
            </g>
          );
        }

        if (track.kind === "curves") {
          const vertical = track.log
            ? [0.2, 2, 20, 200, 2000].map((v) => logarithmic([0.2, 2000], [left, right])(v))
            : [0.25, 0.5, 0.75].map((f) => left + f * track.width);
          return (
            <g key={ti}>
              <clipPath id={clip}>
                <rect x={left} y={HEADER} width={track.width} height={PLOT} />
              </clipPath>
              <text x={left + 4} y={14} className="track-title">
                {track.title}
              </text>
              {track.curves.map((spec, ci) => {
                const present = Boolean(data.curves[spec.curve]);
                const row = 30 + ci * 14;
                return (
                  <g key={spec.curve} opacity={present ? 1 : 0.4}>
                    <line x1={left + 4} x2={right - 4} y1={row + 3} y2={row + 3} stroke={spec.colour} strokeDasharray={spec.dash} />
                    <text x={left + 4} y={row} className="scale" fill={spec.colour}>
                      {spec.domain[0]}
                    </text>
                    <text x={left + track.width / 2} y={row} className="scale strong" textAnchor="middle" fill={spec.colour}>
                      {present ? `${spec.label} ${spec.unit}` : `${spec.label} not logged`}
                    </text>
                    <text x={right - 4} y={row} className="scale" textAnchor="end" fill={spec.colour}>
                      {spec.domain[1]}
                    </text>
                  </g>
                );
              })}
              {plotRect}
              {grid}
              {vertical.map((vx) => (
                <line key={vx} x1={vx} x2={vx} y1={HEADER} y2={HEADER + PLOT} className="grid" />
              ))}
              <g clipPath={`url(#${clip})`}>
                {track.curves.map((spec) => {
                  const values = data.curves[spec.curve];
                  if (!values) return null;
                  const x = spec.log
                    ? logarithmic(spec.domain, [left, right])
                    : linear(spec.domain, [left, right]);
                  const parts = segments(data.depth, values, view, PLOT);
                  return (
                    <g key={spec.curve}>
                      {spec.fill &&
                        parts.map((p, i) => (
                          <path
                            key={`f${i}`}
                            d={`${pathOf(p, x, y)}L${left} ${y(p[p.length - 1]?.[0] ?? 0)}L${left} ${y(p[0]?.[0] ?? 0)}Z`}
                            fill={spec.fill}
                          />
                        ))}
                      {parts.map((p, i) => (
                        <path
                          key={i}
                          d={pathOf(p, x, y)}
                          className="curve"
                          stroke={spec.colour}
                          strokeDasharray={spec.dash}
                          opacity={spec.faint ? 0.55 : 1}
                        />
                      ))}
                    </g>
                  );
                })}
              </g>
            </g>
          );
        }

        if (track.kind === "lithology" || track.kind === "labels") {
          const values = track.kind === "lithology" ? data.class : (labels ?? []);
          const strip = track.kind === "labels" ? 6 : 0;
          return (
            <g key={ti}>
              <text x={left + track.width / 2} y={14} className="track-title" textAnchor="middle">
                {track.kind === "lithology" ? "Predicted" : "In the file"}
              </text>
              <text x={left + track.width / 2} y={30} className="scale" textAnchor="middle">
                lithology
              </text>
              {track.kind === "labels" && (
                <text x={left + track.width / 2} y={44} className="scale mismatch-key" textAnchor="middle">
                  red: disagrees
                </text>
              )}
              {track.kind === "lithology" && (
                <text x={left + track.width / 2} y={44} className="scale" textAnchor="middle">
                  faded: no GR
                </text>
              )}
              {plotRect}
              {column(values, left, track.width - strip, track.kind)}
              {track.kind === "lithology" &&
                noGamma &&
                runs(data.depth, noGamma, view).map((run, i) => {
                  const top = Math.max(y(run.top), HEADER);
                  const h = Math.min(y(run.base), HEADER + PLOT) - top;
                  return h > 0 ? <rect key={`n${i}`} x={left} y={top} width={track.width} height={h} className="no-data" /> : null;
                })}
              {track.kind === "labels" &&
                mismatch &&
                runs(data.depth, mismatch, view).map((run, i) => (
                  <rect
                    key={`m${i}`}
                    x={right - strip}
                    y={Math.max(y(run.top), HEADER)}
                    width={strip}
                    height={Math.max(1, Math.min(y(run.base), HEADER + PLOT) - Math.max(y(run.top), HEADER))}
                    className="mismatch"
                  />
                ))}
            </g>
          );
        }

        const x = linear([0, 1], [left, right]);
        const parts = segments(data.depth, data.confidence, view, PLOT);
        return (
          <g key={ti}>
            <clipPath id={clip}>
              <rect x={left} y={HEADER} width={track.width} height={PLOT} />
            </clipPath>
            <text x={left + track.width / 2} y={14} className="track-title" textAnchor="middle">
              Confidence
            </text>
            <text x={left + 4} y={30} className="scale">
              0
            </text>
            <text x={right - 4} y={30} className="scale" textAnchor="end">
              1
            </text>
            {plotRect}
            {grid}
            <line x1={x(0.5)} x2={x(0.5)} y1={HEADER} y2={HEADER + PLOT} className="grid strong-grid" />
            <g clipPath={`url(#${clip})`}>
              {parts.map((p, i) => (
                <path
                  key={i}
                  d={`${pathOf(p, x, y)}L${left} ${y(p[p.length - 1]?.[0] ?? 0)}L${left} ${y(p[0]?.[0] ?? 0)}Z`}
                  className="confidence"
                />
              ))}
            </g>
          </g>
        );
      })}
      {hover !== null && data.depth[hover] !== undefined && (
        <g className="crosshair" pointerEvents="none">
          <line x1={0} x2={width} y1={y(data.depth[hover])} y2={y(data.depth[hover])} />
          <rect x={2} y={y(data.depth[hover]) - 9} width={54} height={18} rx={4} />
          <text x={29} y={y(data.depth[hover]) + 4} textAnchor="middle">
            {data.depth[hover].toFixed(1)}
          </text>
        </g>
      )}
    </svg>
  );
}
