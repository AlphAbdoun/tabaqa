export type ModelName = "ensemble" | "sequence" | "boosting";
export type CurveName = "GR" | "RHOB" | "NPHI" | "DTC" | "PEF" | "RDEP" | "RMED" | "CALI";

export interface Health {
  status: string;
  version: string;
  models: ModelName[];
}

export interface LithologyClass {
  index: number;
  code: number;
  name: string;
  colour: string;
}

export interface Interval {
  top: number;
  base: number;
  lithology: string;
  code: number;
  confidence: number;
}

export interface Comparison {
  samples: number;
  accuracy: number;
  penalty_score?: number;
}

export interface Prediction {
  well: string;
  model: ModelName;
  samples: number;
  top: number;
  base: number;
  curves_found: Record<string, string>;
  notes: string[];
  intervals: Interval[];
  depth: number[];
  class: number[];
  confidence: number[];
  comparison: Comparison | null;
  curves: Partial<Record<CurveName, (number | null)[]>>;
  labels?: (number | null)[];
  probabilities?: number[][];
}

const base = "/api";

async function failure(response: Response): Promise<Error> {
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body.detail === "string") return new Error(body.detail);
  } catch {
    // the body was not JSON
  }
  return new Error(`${response.status} ${response.statusText}`);
}

async function getJson<T>(path: string): Promise<T> {
  const response = await fetch(`${base}${path}`);
  if (!response.ok) throw await failure(response);
  return (await response.json()) as T;
}

export const health = () => getJson<Health>("/health");
export const classes = () => getJson<LithologyClass[]>("/classes");

function upload(file: File, params: Record<string, string>, signal?: AbortSignal): Promise<Response> {
  const form = new FormData();
  form.append("file", file);
  return fetch(`${base}/predict?${new URLSearchParams(params)}`, { method: "POST", body: form, signal });
}

export async function predict(file: File, model: ModelName, signal?: AbortSignal): Promise<Prediction> {
  const response = await upload(file, { model, probabilities: "true" }, signal);
  if (!response.ok) throw await failure(response);
  return (await response.json()) as Prediction;
}

export async function download(file: File, model: ModelName, output: "csv" | "las"): Promise<void> {
  const response = await upload(file, { model, output, probabilities: String(output === "csv") });
  if (!response.ok) throw await failure(response);
  const url = URL.createObjectURL(await response.blob());
  const link = document.createElement("a");
  link.href = url;
  link.download = `${file.name.replace(/\.las$/i, "")}_lithology.${output}`;
  link.click();
  URL.revokeObjectURL(url);
}
