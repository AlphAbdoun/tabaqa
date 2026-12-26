import { useRef } from "react";
import type { LithologyClass, Prediction } from "../api";
import { clampWindow, linear, runs, type Range } from "../scale";
import { HEADER, PLOT } from "./Tracks";

interface Props {
  data: Prediction;
  classes: LithologyClass[];
  view: Range;
  limits: Range;
  onView: (view: Range) => void;
}

/** The whole well at a glance; drag or click to move the window shown in the tracks. */
export function Overview({ data, classes, view, limits, onView }: Props) {
  const ref = useRef<SVGSVGElement>(null);
  const dragging = useRef(false);
  const y = linear(limits, [HEADER, HEADER + PLOT]);
  const move = (clientY: number) => {
    const box = ref.current?.getBoundingClientRect();
    if (!box) return;
    const share = Math.min(Math.max((clientY - box.top - HEADER) / PLOT, 0), 1);
    const centre = limits[0] + share * (limits[1] - limits[0]);
    const half = (view[1] - view[0]) / 2;
    onView(clampWindow([centre - half, centre + half], limits));
  };

  return (
    <svg
      ref={ref}
      className="overview"
      width={46}
      height={HEADER + PLOT + 1}
      onPointerDown={(event) => {
        dragging.current = true;
        event.currentTarget.setPointerCapture(event.pointerId);
        move(event.clientY);
      }}
      onPointerMove={(event) => dragging.current && move(event.clientY)}
      onPointerUp={() => {
        dragging.current = false;
      }}
    >
      <text x={23} y={14} className="track-title" textAnchor="middle">
        Well
      </text>
      <text x={23} y={30} className="scale" textAnchor="middle">
        {Math.round(limits[0])}
      </text>
      <text x={23} y={44} className="scale" textAnchor="middle">
        to {Math.round(limits[1])}
      </text>
      <rect x={8} y={HEADER} width={30} height={PLOT} className="plot-bg" />
      {runs(data.depth, data.class, limits).map((run, i) => (
        <rect
          key={i}
          x={8}
          y={y(run.top)}
          width={30}
          height={Math.max(0.6, y(run.base) - y(run.top))}
          fill={classes[run.value]?.colour}
        />
      ))}
      <rect x={3} y={y(view[0])} width={40} height={Math.max(4, y(view[1]) - y(view[0]))} className="window" rx={3} />
    </svg>
  );
}
