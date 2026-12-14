import { useCallback, useEffect, useRef, useState } from "react";
import { RefreshCw, ServerCrash } from "lucide-react";
import Header, { LogoMark } from "./components/Header.jsx";
import ModelCard from "./components/ModelCard.jsx";
import PredictCard from "./components/PredictCard.jsx";
import ResultCard from "./components/ResultCard.jsx";
import { apiUrl, request } from "./lib/api.js";

// Follows the OS theme until the user picks one explicitly with the toggle.
function useTheme() {
  const [theme, setTheme] = useState(() => (document.documentElement.classList.contains("dark") ? "dark" : "light"));

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
  }, [theme]);

  useEffect(() => {
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    const follow = (event) => {
      let saved = null;
      try {
        saved = localStorage.getItem("mlplant.theme");
      } catch {
        /* ignore */
      }
      if (!saved) setTheme(event.matches ? "dark" : "light");
    };
    media.addEventListener("change", follow);
    return () => media.removeEventListener("change", follow);
  }, []);

  const toggle = () =>
    setTheme((current) => {
      const next = current === "dark" ? "light" : "dark";
      try {
        localStorage.setItem("mlplant.theme", next);
      } catch {
        /* ignore */
      }
      return next;
    });
  return [theme, toggle];
}

function Skeleton() {
  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,1fr)_380px]" aria-busy="true">
      <div className="card h-96 animate-pulse" />
      <div className="space-y-6">
        <div className="card h-64 animate-pulse" />
        <div className="card h-48 animate-pulse" />
      </div>
    </div>
  );
}

function Offline({ onRetry, message }) {
  return (
    <div className="card mx-auto max-w-lg p-8 text-center">
      <span className="mx-auto mb-4 grid size-12 place-items-center rounded-2xl bg-rose-50 text-rose-600 dark:bg-rose-500/10 dark:text-rose-400">
        <ServerCrash className="size-6" />
      </span>
      <h2 className="font-semibold">Cannot reach the API</h2>
      <p className="mt-1 text-sm text-zinc-500">{message}</p>
      <p className="mt-3 text-xs text-zinc-500">
        Start it with <code className="rounded bg-zinc-100 px-1.5 py-0.5 font-mono dark:bg-zinc-800">uvicorn main:app</code>
      </p>
      <button type="button" className="btn-ghost mt-5" onClick={onRetry}>
        <RefreshCw className="size-4" />
        Retry
      </button>
    </div>
  );
}

export default function App() {
  const [theme, toggleTheme] = useTheme();
  const [info, setInfo] = useState(null);
  const [status, setStatus] = useState("loading");
  const statusRef = useRef(status);
  statusRef.current = status;
  const [loadError, setLoadError] = useState("");
  const [result, setResult] = useState(null);
  const [lastPayload, setLastPayload] = useState(null);
  const [submitting, setSubmitting] = useState(false);
  const [predictError, setPredictError] = useState("");

  const loadInfo = useCallback(async () => {
    try {
      const { data } = await request("/info");
      setInfo(data);
      setStatus(data.ready ? "ready" : "degraded");
      setLoadError("");
      if (data.title) document.title = data.title;
    } catch (err) {
      setStatus("offline");
      setLoadError(err.message || "Network error");
    }
  }, []);

  useEffect(() => {
    loadInfo();
  }, [loadInfo]);

  // Keep the status pill honest; refresh the model card when readiness flips.
  useEffect(() => {
    const timer = setInterval(async () => {
      try {
        await request("/ready");
        if (statusRef.current !== "ready") loadInfo();
        setStatus("ready");
      } catch (err) {
        setStatus(err.status === 503 ? "degraded" : "offline");
      }
    }, 15000);
    return () => clearInterval(timer);
  }, [loadInfo]);

  const predict = async (payload) => {
    setSubmitting(true);
    setPredictError("");
    setLastPayload(payload);
    try {
      setResult(await request("/predict", { method: "POST", body: payload }));
    } catch (err) {
      setPredictError(err.status === 401 ? "Unauthorized: set a valid API key (key icon in the header)." : err.message);
    } finally {
      setSubmitting(false);
    }
  };

  const title = info?.title || "mlplant";
  const fields = info?.input_fields || [];

  return (
    <div className="relative isolate min-h-dvh">
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-x-0 top-0 -z-10 h-80 bg-[radial-gradient(60%_100%_at_50%_0%,color-mix(in_oklab,var(--color-brand-500)_16%,transparent),transparent)]"
      />
      <Header title={title} status={status} theme={theme} onToggleTheme={toggleTheme} />

      <main className="mx-auto max-w-6xl px-4 pt-8 pb-16 sm:px-6 sm:pt-12">
        <section className="mb-8 space-y-3">
          <h1 className="text-2xl font-semibold tracking-tight text-balance sm:text-3xl">{title}</h1>
          <p className="max-w-2xl text-sm text-zinc-500 text-pretty sm:text-base">
            {info?.model?.target
              ? <>Predicts <span className="font-mono text-zinc-700 dark:text-zinc-300">{info.model.target}</span> ({info.model.task}) from {fields.length} input feature{fields.length === 1 ? "" : "s"}.</>
              : "Model inference playground for this API."}
          </p>
        </section>

        {status === "offline" && !info ? (
          <Offline onRetry={loadInfo} message={loadError} />
        ) : !info ? (
          <Skeleton />
        ) : (
          <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-[minmax(0,1fr)_380px]">
            <PredictCard
              fields={fields}
              freeForm={fields.length === 0}
              ready={status === "ready"}
              onPredict={predict}
              submitting={submitting}
              error={
                predictError ||
                (status === "degraded" ? "The model is not loaded yet. Run `python train_pipeline.py`, then POST /reload." : "")
              }
            />
            <div className="min-w-0 space-y-6 lg:sticky lg:top-20">
              <ResultCard result={result} payload={lastPayload} />
              <ModelCard info={info} />
            </div>
          </div>
        )}
      </main>

      <footer className="border-t border-zinc-200/70 py-6 text-xs text-zinc-500 dark:border-zinc-800/70">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-x-4 gap-y-2 px-4 sm:px-6">
          <span className="inline-flex items-center gap-1.5">
            <LogoMark className="h-3.5 w-auto text-brand-600" />
            Generated by mlplant {info?.mlplant_version ? `v${info.mlplant_version}` : ""}
          </span>
          {info?.version && <span>API v{info.version}</span>}
          <a className="ml-auto hover:text-zinc-800 dark:hover:text-zinc-200" href={apiUrl("/redoc")} target="_blank" rel="noreferrer">
            ReDoc
          </a>
          <a className="hover:text-zinc-800 dark:hover:text-zinc-200" href={apiUrl("/openapi.json")} target="_blank" rel="noreferrer">
            OpenAPI
          </a>
        </div>
      </footer>
    </div>
  );
}
