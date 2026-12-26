export type Range = [number, number];
export type Point = [depth: number, value: number];

export function linear([d0, d1]: Range, [r0, r1]: Range): (x: number) => number {
  const k = d1 === d0 ? 0 : (r1 - r0) / (d1 - d0);
  return (x) => r0 + (x - d0) * k;
}

export function logarithmic([d0, d1]: Range, range: Range): (x: number) => number {
  const scale = linear([Math.log10(d0), Math.log10(d1)], range);
  return (x) => scale(Math.log10(Math.min(Math.max(x, d0), d1)));
}

/** First index whose value is at least x, in an ascending array. */
export function bisect(sorted: readonly number[], x: number): number {
  let lo = 0;
  let hi = sorted.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if ((sorted[mid] as number) < x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

export function indexAt(depth: readonly number[], x: number): number {
  const i = bisect(depth, x);
  if (i <= 0) return 0;
  if (i >= depth.length) return depth.length - 1;
  return x - (depth[i - 1] as number) <= (depth[i] as number) - x ? i - 1 : i;
}

/**
 * Line segments for the samples in [top, base], broken at missing values. When there are
 * more samples than buckets, each bucket keeps its minimum and maximum so spikes survive.
 */
export function segments(
  depth: readonly number[],
  values: readonly (number | null)[],
  [top, base]: Range,
  buckets: number,
): Point[][] {
  const i0 = Math.max(0, bisect(depth, top) - 1);
  const i1 = Math.min(depth.length, bisect(depth, base) + 1);
  const perBucket = Math.max(1, Math.ceil((i1 - i0) / Math.max(1, buckets)));
  const out: Point[][] = [];
  let current: Point[] = [];
  const close = () => {
    if (current.length) out.push(current);
    current = [];
  };
  for (let start = i0; start < i1; start += perBucket) {
    const end = Math.min(i1, start + perBucket);
    let lo: Point | null = null;
    let hi: Point | null = null;
    let gap = false;
    for (let i = start; i < end; i++) {
      const v = values[i];
      if (v === null || v === undefined || Number.isNaN(v)) {
        gap = true;
        continue;
      }
      const p: Point = [depth[i] as number, v];
      if (!lo || v < lo[1]) lo = p;
      if (!hi || v > hi[1]) hi = p;
    }
    if (!lo || !hi) {
      close();
      continue;
    }
    if (perBucket === 1 && gap) close();
    if (lo === hi) current.push(lo);
    else current.push(...(lo[0] <= hi[0] ? [lo, hi] : [hi, lo]));
  }
  close();
  return out;
}

export interface Run {
  top: number;
  base: number;
  value: number;
}

/** Consecutive samples with the same value, each extended half a step to touch its neighbours. */
export function runs(depth: readonly number[], values: readonly (number | null)[], [top, base]: Range): Run[] {
  const i0 = Math.max(0, bisect(depth, top) - 1);
  const i1 = Math.min(depth.length, bisect(depth, base) + 1);
  const half = depth.length > 1 ? ((depth[1] as number) - (depth[0] as number)) / 2 : 0;
  const out: Run[] = [];
  for (let i = i0; i < i1; i++) {
    const v = values[i];
    if (v === null || v === undefined) continue;
    const last = out[out.length - 1];
    const d = depth[i] as number;
    if (last && last.value === v && d - last.base <= 3 * half + 1e-9) last.base = d + half;
    else out.push({ top: d - half, base: d + half, value: v });
  }
  return out;
}

/** Metres of each class, counting one sample step per sample. */
export function thickness(depth: readonly number[], classes: readonly number[], count: number): number[] {
  const step = depth.length > 1 ? ((depth[depth.length - 1] as number) - (depth[0] as number)) / (depth.length - 1) : 0;
  const out = new Array<number>(count).fill(0);
  for (const c of classes) out[c] = (out[c] ?? 0) + step;
  return out;
}

export function clampWindow([top, base]: Range, [min, max]: Range, minSpan = 5): Range {
  let span = Math.min(Math.max(base - top, minSpan), max - min);
  let t = Math.min(Math.max(top, min), max - span);
  if (!Number.isFinite(t)) t = min;
  span = Math.max(span, 0);
  return [t, t + span];
}

export function zoom([top, base]: Range, centre: number, factor: number, limits: Range): Range {
  return clampWindow([centre - (centre - top) * factor, centre + (base - centre) * factor], limits);
}

export function ticks([top, base]: Range, target = 8): number[] {
  const span = base - top;
  if (!(span > 0)) return [];
  const raw = span / target;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10]
    .map((m) => m * power)
    .reduce((best, c) => (Math.abs(Math.log(c / raw)) < Math.abs(Math.log(best / raw)) ? c : best));
  const out: number[] = [];
  for (let t = Math.ceil(top / step) * step; t <= base + 1e-9; t += step) out.push(Number(t.toFixed(6)));
  return out;
}
