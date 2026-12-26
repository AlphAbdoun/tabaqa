import { describe, expect, it } from "vitest";
import { bisect, clampWindow, indexAt, linear, logarithmic, runs, segments, thickness, ticks, zoom } from "./scale";

const depth = Array.from({ length: 11 }, (_, i) => 100 + i);

describe("scales", () => {
  it("map linearly and logarithmically", () => {
    expect(linear([0, 10], [0, 100])(2.5)).toBe(25);
    expect(linear([140, 40], [0, 100])(40)).toBe(100);
    const log = logarithmic([0.2, 200], [0, 300]);
    expect(log(2)).toBeCloseTo(100);
    expect(log(0.01)).toBe(0);
  });
});

describe("depth lookup", () => {
  it("finds the nearest sample", () => {
    expect(bisect(depth, 103.5)).toBe(4);
    expect(indexAt(depth, 103.4)).toBe(3);
    expect(indexAt(depth, 50)).toBe(0);
    expect(indexAt(depth, 999)).toBe(10);
  });
});

describe("segments", () => {
  it("breaks lines at missing values", () => {
    const values = [1, 2, null, 4, 5, 6, null, null, 9, 10, 11];
    const out = segments(depth, values, [100, 110], 100);
    expect(out.map((s) => s.length)).toEqual([2, 3, 3]);
  });

  it("keeps spikes when decimating", () => {
    const many = Array.from({ length: 1000 }, (_, i) => i * 0.1);
    const values = many.map((_, i) => (i === 517 ? 500 : 1));
    const out = segments(many, values, [0, 100], 50).flat();
    expect(out.length).toBeLessThanOrEqual(100);
    expect(Math.max(...out.map((p) => p[1]))).toBe(500);
  });
});

describe("runs and thickness", () => {
  it("merge equal neighbours and skip missing labels", () => {
    const classes = [2, 2, 2, 0, 0, null, null, 2, 2, 5, 5];
    const out = runs(depth, classes, [100, 110]);
    expect(out.map((r) => r.value)).toEqual([2, 0, 2, 5]);
    expect(out[0]).toEqual({ top: 99.5, base: 102.5, value: 2 });
  });

  it("adds up metres per class", () => {
    expect(thickness(depth, [0, 0, 1, 1, 1, 2, 2, 2, 2, 2, 2], 3)).toEqual([2, 3, 6]);
  });
});

describe("window", () => {
  it("stays inside the well and keeps a minimum span", () => {
    expect(clampWindow([-50, 10], [0, 1000])).toEqual([0, 60]);
    expect(clampWindow([990, 991], [0, 1000])).toEqual([990, 995]);
    expect(clampWindow([999, 1004], [0, 1000])).toEqual([995, 1000]);
    expect(clampWindow([0, 5000], [0, 1000])).toEqual([0, 1000]);
  });

  it("zooms around the pointer", () => {
    expect(zoom([100, 200], 150, 0.5, [0, 1000])).toEqual([125, 175]);
    expect(zoom([100, 200], 100, 2, [0, 1000])).toEqual([100, 300]);
  });

  it("picks round tick steps", () => {
    expect(ticks([1013, 1187], 8)).toEqual([1020, 1040, 1060, 1080, 1100, 1120, 1140, 1160, 1180]);
    expect(ticks([0, 0])).toEqual([]);
  });
});
