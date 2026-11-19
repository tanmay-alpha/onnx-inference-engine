// =====================================================================
// Crucible server API client.
//
// Every protected request authenticates with `Authorization: Bearer <JWT>`
// (the token returned by POST /auth/login). Network failures surface as
// BackendOfflineError so pages can show an explicit "backend offline" state
// instead of breaking. Nothing here fabricates data: when the server cannot
// answer, callers get an error, not a fallback.
//
// A stored token that has expired, or that the API rejects with 401, is
// cleared and SESSION_EXPIRED_EVENT is dispatched; the root route sends
// guarded pages to /login.
// =====================================================================

export const API_BASE: string = (
  (import.meta.env.VITE_API_URL as string | undefined) || "http://localhost:8000"
).replace(/\/+$/, "");

export class BackendOfflineError extends Error {
  constructor() {
    super(`Backend offline: could not reach the Crucible API at ${API_BASE}.`);
    this.name = "BackendOfflineError";
  }
}

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

// ---- Session (JWT + email in localStorage) ----

const TOKEN_KEY = "crucible_token";
const USER_KEY = "crucible_user";

/** Dispatched on `window` whenever the stored session changes (login, logout, expiry). */
export const AUTH_CHANGE_EVENT = "crucible:auth-change";
/** Dispatched on `window` when the stored token expired or the API rejected it (401). */
export const SESSION_EXPIRED_EVENT = "crucible:session-expired";

/** True when the JWT's `exp` claim has passed, or the token is not a decodable JWT. */
function tokenExpired(token: string): boolean {
  try {
    const b64 = token.split(".")[1].replace(/-/g, "+").replace(/_/g, "/");
    const payload: unknown = JSON.parse(atob(b64));
    if (!payload || typeof payload !== "object") return true;
    if (!("exp" in payload)) return false;
    return typeof payload.exp === "number" && payload.exp * 1000 <= Date.now();
  } catch {
    return true;
  }
}

/** Set when the session ended by expiry/401 (not by logout) until the next login. */
let sessionExpired = false;

function storeSession(token: string, email: string): void {
  sessionExpired = false;
  localStorage.setItem(TOKEN_KEY, token);
  localStorage.setItem(USER_KEY, email);
  window.dispatchEvent(new Event(AUTH_CHANGE_EVENT));
}

export function logout(): void {
  if (typeof window === "undefined") return;
  sessionExpired = false;
  localStorage.removeItem(TOKEN_KEY);
  localStorage.removeItem(USER_KEY);
  window.dispatchEvent(new Event(AUTH_CHANGE_EVENT));
}

/** Clears the stored session because the token expired or the API rejected it. */
function expireSession(): void {
  logout();
  sessionExpired = true;
  window.dispatchEvent(new Event(SESSION_EXPIRED_EVENT));
}

/**
 * Stored session state. A token past its `exp` is cleared here; "expired"
 * persists (expiry or API 401) until the next login or logout.
 */
export function sessionStatus(): "valid" | "expired" | "none" {
  if (typeof window === "undefined") return "none";
  const token = localStorage.getItem(TOKEN_KEY);
  if (token && tokenExpired(token)) expireSession();
  else if (token) return "valid";
  return sessionExpired ? "expired" : "none";
}

/** The stored JWT, or null when logged out or expired. */
export function getToken(): string | null {
  return sessionStatus() === "valid" ? localStorage.getItem(TOKEN_KEY) : null;
}

export function getUserEmail(): string {
  if (typeof window === "undefined") return "";
  return localStorage.getItem(USER_KEY) || "";
}

function errorDetail(body: unknown, fallback: string): string {
  if (body && typeof body === "object" && "detail" in body) {
    const d = (body as { detail: unknown }).detail;
    if (typeof d === "string") return d;
    if (Array.isArray(d)) {
      return d
        .map((e) =>
          e && typeof e === "object" && "msg" in e
            ? String((e as { msg: unknown }).msg)
            : String(e),
        )
        .join("; ");
    }
  }
  return fallback;
}

interface ApiRequest {
  method?: "GET" | "POST" | "DELETE";
  /** JSON request body. */
  json?: unknown;
  /** Multipart request body. */
  form?: FormData;
  /**
   * Send the stored JWT. Without a valid token the request is not made; a 401
   * from the API clears the session (see expireSession).
   */
  auth?: boolean;
  /** Explicit bearer token (used right after login, before it is stored). */
  token?: string;
}

/** fetch() against the API. Throws BackendOfflineError / ApiError; returns parsed JSON. */
async function apiFetch<T>(path: string, fallbackError: string, req: ApiRequest = {}): Promise<T> {
  const headers: Record<string, string> = {};
  let body: BodyInit | undefined;
  if (req.json !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(req.json);
  } else if (req.form) {
    body = req.form;
  }
  let token = req.token;
  if (req.auth) {
    token = getToken() ?? undefined;
    if (!token) {
      throw new ApiError(
        sessionStatus() === "expired"
          ? "Session expired — please log in again."
          : "Not logged in — please log in.",
        401,
      );
    }
  }
  if (token) headers.Authorization = `Bearer ${token}`;

  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, { method: req.method ?? "GET", headers, body });
  } catch {
    throw new BackendOfflineError();
  }
  if (!res.ok) {
    const detail = await res.json().catch(() => null);
    if (res.status === 401 && req.auth) {
      // Parallel requests may all fail; only the one whose token is still stored ends the session.
      if (localStorage.getItem(TOKEN_KEY) === token) expireSession();
      throw new ApiError(
        `Session expired or invalid (${errorDetail(detail, "HTTP 401")}) — please log in again.`,
        401,
      );
    }
    throw new ApiError(`${errorDetail(detail, fallbackError)} (HTTP ${res.status})`, res.status);
  }
  return (await res.json()) as T;
}

// ---- Types (mirror the server contract) ----

export interface TensorInfo {
  name: string;
  /** -1 marks a symbolic dimension; null when the model declares no shape. */
  shape: number[] | null;
  dtype: string;
}

export interface RegisteredModel {
  id: string;
  name: string;
  size_bytes: number;
  created_at: string;
  opset: number | null;
  operators_used: string[];
  all_supported: boolean;
  unsupported_reasons: string[];
  inputs: TensorInfo[];
  outputs: TensorInfo[];
}

export interface ConvertResult {
  onnx_model_id: string;
  name: string;
  size_bytes: number;
  opset: number | null;
  operators_used: string[];
  all_supported: boolean;
  unsupported_ops: string[];
  unsupported_reasons: string[];
  inputs: TensorInfo[];
  outputs: TensorInfo[];
}

export interface InferResult {
  model_id: string;
  output: number[];
  output_shape: number[];
  /** Server-side engine time only (perf_counter around crucible_py.run). */
  inference_time_ms: number;
  backend: string;
  engine: string;
}

export interface HealthInfo {
  status: string;
  engine: string;
  native_available: boolean;
  version: string;
}

export interface ApiKeyInfo {
  id: string;
  name: string;
  key_prefix: string;
  is_active: boolean;
  rate_limit: number;
  last_used: string | null;
  created_at: string;
  expires_at: string | null;
}

export interface ApiKeyCreated extends ApiKeyInfo {
  /** The full key; returned only once, at creation. */
  full_key: string;
}

export interface InferenceLog {
  id: string;
  model_id: string;
  latency_ms: number;
  backend: string;
  input_shape: number[];
  output_shape: number[];
  status: string;
  created_at: string;
}

export interface AuthUser {
  id: string;
  email: string;
  full_name: string | null;
  is_active: boolean;
  created_at: string;
}

export interface FraudHistoryRecord {
  id: string;
  tx_type: string;
  amount: number;
  orig_before: number;
  orig_after: number;
  dest_before: number;
  dest_after: number;
  probability: number;
  verdict: string;
  execution_mode: string;
  latency_ms: number;
  created_at: string;
}

export interface InferenceAnalytics {
  period_days: number;
  data: {
    date: string;
    count: number;
    avg_latency_ms: number;
    min_latency_ms: number;
    max_latency_ms: number;
  }[];
}

export interface FraudAnalytics {
  period_days: number;
  data: {
    date: string;
    total: number;
    fraud_count: number;
    avg_probability: number;
  }[];
}

export interface ModelUsage {
  id: string;
  name: string;
  usage_count: number;
  inference_count: number;
  avg_latency_ms: number;
  last_used: string | null;
}

// ---- Health ----

/** GET /health. Throws BackendOfflineError when the API is unreachable. */
export async function getHealth(): Promise<HealthInfo> {
  return apiFetch<HealthInfo>("/health", "Health check failed");
}

// ---- Auth ----

export async function register(
  email: string,
  password: string,
  fullName: string,
): Promise<AuthUser> {
  return apiFetch<AuthUser>("/auth/register", "Registration failed", {
    method: "POST",
    json: { email, password, full_name: fullName },
  });
}

/** POST /auth/login, then stores the JWT and the account email (from GET /auth/me). */
export async function login(email: string, password: string): Promise<void> {
  const { access_token } = await apiFetch<{ access_token: string }>("/auth/login", "Login failed", {
    method: "POST",
    json: { email, password },
  });
  const user = await apiFetch<AuthUser>("/auth/me", "Could not load your account", {
    token: access_token,
  });
  storeSession(access_token, user.email);
}

// ---- API keys ----

export async function createApiKey(name: string, expiresInDays?: number): Promise<ApiKeyCreated> {
  return apiFetch<ApiKeyCreated>("/auth/api-key", "Failed to create API key", {
    method: "POST",
    json: { name, expires_in_days: expiresInDays ?? null },
    auth: true,
  });
}

export async function listApiKeys(): Promise<ApiKeyInfo[]> {
  return apiFetch<ApiKeyInfo[]>("/auth/api-keys", "Failed to list API keys", { auth: true });
}

export async function revokeApiKey(keyId: string): Promise<void> {
  await apiFetch<unknown>(
    `/auth/api-key/${encodeURIComponent(keyId)}`,
    "Failed to revoke API key",
    {
      method: "DELETE",
      auth: true,
    },
  );
}

// ---- Models ----

export async function fetchModels(): Promise<RegisteredModel[]> {
  const data = await apiFetch<{ models: RegisteredModel[] }>("/models", "Failed to list models", {
    auth: true,
  });
  return data.models;
}

export async function getModel(modelId: string): Promise<RegisteredModel> {
  return apiFetch<RegisteredModel>(
    `/models/${encodeURIComponent(modelId)}`,
    "Failed to load model",
    {
      auth: true,
    },
  );
}

/** POST /convert — stores the model (even if unsupported) and returns its static analysis. */
export async function uploadModel(file: File | Blob, fileName: string): Promise<ConvertResult> {
  const form = new FormData();
  form.append("model_file", file, fileName);
  return apiFetch<ConvertResult>("/convert", "Model upload failed", {
    method: "POST",
    form,
    auth: true,
  });
}

export async function deleteModel(modelId: string): Promise<void> {
  await apiFetch<unknown>(`/models/${encodeURIComponent(modelId)}`, "Delete failed", {
    method: "DELETE",
    auth: true,
  });
}

// ---- Inference ----

export async function runInference(
  modelId: string,
  inputData: number[],
  inputShape: number[],
): Promise<InferResult> {
  return apiFetch<InferResult>("/infer", "Inference failed", {
    method: "POST",
    json: { model_id: modelId, input: inputData, input_shape: inputShape },
    auth: true,
  });
}

/** GET /inference/logs — the caller's own inference history (engine latency per call). */
export async function getInferenceLogs(limit = 200): Promise<InferenceLog[]> {
  const data = await apiFetch<{ logs: InferenceLog[] }>(
    `/inference/logs?limit=${limit}`,
    "Failed to load inference logs",
    { auth: true },
  );
  return data.logs;
}

// ---- Fraud logging (requires login) ----

export async function logFraudDetection(data: {
  tx_type: string;
  amount: number;
  orig_before: number;
  orig_after: number;
  dest_before: number;
  dest_after: number;
  probability: number;
  verdict: string;
  execution_mode?: string;
  latency_ms?: number;
}): Promise<FraudHistoryRecord> {
  return apiFetch<FraudHistoryRecord>("/fraud/log", "Failed to log fraud check", {
    method: "POST",
    json: data,
    auth: true,
  });
}

export async function getFraudHistory(): Promise<FraudHistoryRecord[]> {
  const data = await apiFetch<{ history: FraudHistoryRecord[] }>(
    "/fraud/history",
    "Failed to load fraud history",
    { auth: true },
  );
  return data.history;
}

// ---- Analytics (dashboard) ----

export async function getInferenceAnalytics(days: number): Promise<InferenceAnalytics> {
  return apiFetch<InferenceAnalytics>(
    `/analytics/inference?days=${days}`,
    "Failed to load inference analytics",
    { auth: true },
  );
}

export async function getFraudAnalytics(days: number): Promise<FraudAnalytics> {
  return apiFetch<FraudAnalytics>(
    `/analytics/fraud?days=${days}`,
    "Failed to load fraud analytics",
    {
      auth: true,
    },
  );
}

export async function getModelUsage(): Promise<ModelUsage[]> {
  const data = await apiFetch<{ models: ModelUsage[] }>(
    "/analytics/models",
    "Failed to load model usage",
    { auth: true },
  );
  return data.models;
}

// ---- Benchmarks (static file produced by `python benchmarks/run_all.py`) ----

export type BenchmarkRuntime =
  | "crucible-native"
  | "crucible-native-avx2"
  | "onnxruntime-cpu"
  | "onnxruntime-cpu-1t"
  | "pytorch-cpu"
  | "crucible-wasm";

export interface BenchmarkResult {
  model: string;
  input_shape: number[];
  runtime: BenchmarkRuntime | string;
  threads: number;
  status: "ok" | "unsupported";
  mean_ms: number | null;
  median_ms: number | null;
  p95_ms: number | null;
  min_ms: number | null;
  std_ms: number | null;
  throughput_ips: number | null;
  load_ms: number | null;
  max_abs_diff_vs_ort: number | null;
  top1_match: boolean | null;
  note: string | null;
}

export interface BenchmarkFile {
  schema: number;
  generated_at: string;
  git_commit: string;
  environment: {
    cpu: string;
    cores: number;
    os: string;
    python: string;
    compiler: string;
    onnxruntime: string;
    torch: string | null;
    crucible_build: string;
  };
  methodology: { warmup: number; iterations: number; timer: string; notes: string[] };
  results: BenchmarkResult[];
  artifacts: { name: string; bytes: number }[];
}

/**
 * Fetch the measured benchmark file shipped with the site. Returns null when
 * the file has not been generated (HTTP 404 or a non-JSON fallback page).
 */
export async function getBenchmarkFile(): Promise<BenchmarkFile | null> {
  const res = await fetch("/benchmarks/results.json", { cache: "no-store" });
  if (res.status === 404) return null;
  if (!res.ok) throw new Error(`Failed to load /benchmarks/results.json (HTTP ${res.status})`);
  const type = res.headers.get("content-type") || "";
  if (!type.includes("json")) return null;
  const data = (await res.json()) as BenchmarkFile;
  if (data.schema !== 1 || !Array.isArray(data.results)) {
    throw new Error(`Unsupported benchmark file schema: ${String(data.schema)}`);
  }
  return data;
}
