import { useState } from "react";
import { Check, Copy, Sparkles, Timer } from "lucide-react";
import { apiUrl } from "../lib/api.js";
import { formatValue } from "../lib/format.js";

function CopyButton({ text }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      type="button"
      className="btn-ghost h-7 px-2 text-xs"
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text);
          setCopied(true);
          setTimeout(() => setCopied(false), 1400);
        } catch {
          /* clipboard unavailable */
        }
      }}
      aria-label="Copy to clipboard"
    >
      {copied ? <Check className="size-3.5 text-brand-600" /> : <Copy className="size-3.5" />}
      {copied ? "Copied" : "Copy"}
    </button>
  );
}

function Probabilities({ probabilities, prediction }) {
  const entries = Object.entries(probabilities).sort((a, b) => b[1] - a[1]).slice(0, 8);
  return (
    <ul className="space-y-2.5">
      {entries.map(([label, p]) => {
        const top = String(label) === String(prediction);
        return (
          <li key={label} className="space-y-1">
            <div className="flex items-baseline justify-between gap-3 text-sm">
              <span className={`truncate ${top ? "font-semibold" : "text-zinc-600 dark:text-zinc-400"}`}>{label}</span>
              <span className="font-mono text-xs tabular-nums text-zinc-500">{(p * 100).toFixed(1)}%</span>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-zinc-100 dark:bg-zinc-800">
              <div
                className={`h-full rounded-full transition-[width] duration-700 ease-out ${top ? "bg-brand-500" : "bg-zinc-300 dark:bg-zinc-600"}`}
                style={{ width: `${Math.max(p * 100, 1.5)}%` }}
              />
            </div>
          </li>
        );
      })}
    </ul>
  );
}

export default function ResultCard({ result, payload }) {
  const [tab, setTab] = useState("response");

  if (!result) {
    return (
      <section className="card grid min-h-64 place-items-center p-8 text-center" aria-live="polite">
        <div className="max-w-56 space-y-3">
          <span className="mx-auto grid size-12 place-items-center rounded-2xl bg-brand-50 text-brand-600 dark:bg-brand-500/10 dark:text-brand-400">
            <Sparkles className="size-6" />
          </span>
          <p className="text-sm font-medium">No prediction yet</p>
          <p className="text-xs text-zinc-500">Fill in the features and press Predict. The answer shows up here.</p>
        </div>
      </section>
    );
  }

  const { data, elapsed, serverMs } = result;
  const curl = `curl -X POST ${apiUrl("/predict")} \\\n  -H "Content-Type: application/json" \\\n  -d '${JSON.stringify(payload).replace(/'/g, "'\\''")}'`;
  const code = tab === "response" ? JSON.stringify(data, null, 2) : curl;

  return (
    <section className="card animate-fade-in overflow-hidden" aria-live="polite">
      <div className="space-y-1 bg-gradient-to-br from-brand-50 to-transparent px-5 pt-5 pb-4 dark:from-brand-500/10">
        <p className="text-xs font-medium uppercase tracking-wider text-brand-700 dark:text-brand-400">Prediction</p>
        <p className="break-words text-3xl font-semibold tracking-tight sm:text-4xl">{formatValue(data.prediction)}</p>
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 pt-1 text-xs text-zinc-500">
          {data.model && <span className="font-mono">{data.model}</span>}
          <span className="inline-flex items-center gap-1">
            <Timer className="size-3.5" />
            {Math.round(elapsed)} ms{serverMs ? ` (server ${serverMs.toFixed(1)} ms)` : ""}
          </span>
        </div>
      </div>

      {data.probabilities && (
        <div className="border-t border-zinc-200/70 px-5 py-4 dark:border-zinc-800/70">
          <p className="mb-3 text-xs font-medium text-zinc-500">Class probabilities</p>
          <Probabilities probabilities={data.probabilities} prediction={data.prediction} />
        </div>
      )}

      <div className="border-t border-zinc-200/70 dark:border-zinc-800/70">
        <div className="flex items-center gap-1 px-3 pt-2">
          {[
            ["response", "Response"],
            ["curl", "cURL"],
          ].map(([id, label]) => (
            <button
              key={id}
              type="button"
              onClick={() => setTab(id)}
              className={`cursor-pointer rounded-md px-2.5 py-1 text-xs font-medium transition ${
                tab === id ? "bg-zinc-100 text-zinc-900 dark:bg-zinc-800 dark:text-zinc-100" : "text-zinc-500 hover:text-zinc-800 dark:hover:text-zinc-200"
              }`}
            >
              {label}
            </button>
          ))}
          <span className="ml-auto">
            <CopyButton text={code} />
          </span>
        </div>
        <pre className="max-h-64 overflow-auto px-5 pt-2 pb-4 font-mono text-[12px] leading-relaxed text-zinc-700 dark:text-zinc-300">
          {code}
        </pre>
      </div>
    </section>
  );
}
