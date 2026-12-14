const PERCENT_METRICS = /(accuracy|f1|auc|precision|recall|balanced)/i;

export function formatMetric(name, value) {
  if (typeof value !== "number" || Number.isNaN(value)) return String(value);
  if (PERCENT_METRICS.test(name) && value >= 0 && value <= 1) return `${(value * 100).toFixed(1)}%`;
  if (Math.abs(value) >= 1000) return value.toLocaleString(undefined, { maximumFractionDigits: 0 });
  return value.toLocaleString(undefined, { maximumFractionDigits: 4 });
}

export function metricLabel(name) {
  return name
    .replace(/^(notebook|evaluate)\./, "")
    .replace(/_/g, " ")
    .replace(/\b(r2|mae|rmse|mse|auc|roc|f1)\b/gi, (m) => m.toUpperCase());
}

export function formatValue(value) {
  if (value === null || value === undefined) return "—";
  if (typeof value === "number") {
    return Number.isInteger(value)
      ? value.toLocaleString()
      : value.toLocaleString(undefined, { maximumFractionDigits: 4 });
  }
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

export function formatRange(field) {
  if (field.min === null || field.min === undefined || field.max === null || field.max === undefined) return null;
  return `${formatValue(field.min)} – ${formatValue(field.max)}`;
}

export function timeAgo(iso) {
  if (!iso) return null;
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return null;
  const seconds = Math.round((Date.now() - date.getTime()) / 1000);
  const units = [
    ["year", 31536000],
    ["month", 2592000],
    ["day", 86400],
    ["hour", 3600],
    ["minute", 60],
  ];
  const rtf = new Intl.RelativeTimeFormat("en", { numeric: "auto" });
  for (const [unit, size] of units) {
    if (Math.abs(seconds) >= size) return rtf.format(-Math.round(seconds / size), unit);
  }
  return rtf.format(-seconds, "second");
}
