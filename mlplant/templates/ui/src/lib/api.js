// Thin client for the generated FastAPI service.
// Same origin by default (the API serves the built UI); override with VITE_API_BASE_URL.
export const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/+$/, "");

const KEY_STORAGE = "mlplant.apiKey";

export function getApiKey() {
  try {
    return localStorage.getItem(KEY_STORAGE) || "";
  } catch {
    return "";
  }
}

export function setApiKey(value) {
  try {
    if (value) localStorage.setItem(KEY_STORAGE, value);
    else localStorage.removeItem(KEY_STORAGE);
  } catch {
    /* storage unavailable: key lives for this session only */
  }
}

export function apiUrl(path) {
  const base = API_BASE || window.location.origin;
  return `${base}${path}`;
}

function formatDetail(detail, status) {
  if (!detail) return `Request failed (HTTP ${status}).`;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        const where = (item.loc || []).filter((part) => part !== "body").join(" › ");
        return where ? `${where}: ${item.msg}` : item.msg;
      })
      .join("\n");
  }
  return JSON.stringify(detail);
}

export async function request(path, { method = "GET", body, signal } = {}) {
  const headers = { Accept: "application/json" };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const key = getApiKey();
  if (key) headers["X-API-Key"] = key;

  const started = performance.now();
  const response = await fetch(`${API_BASE}${path}`, {
    method,
    headers,
    body: body === undefined ? undefined : JSON.stringify(body),
    signal,
  });
  const elapsed = performance.now() - started;
  let data = null;
  try {
    data = await response.json();
  } catch {
    data = null;
  }
  if (!response.ok) {
    const error = new Error(formatDetail(data?.detail, response.status));
    error.status = response.status;
    error.data = data;
    throw error;
  }
  return { data, elapsed, serverMs: Number(response.headers.get("X-Process-Time-Ms")) || null };
}
