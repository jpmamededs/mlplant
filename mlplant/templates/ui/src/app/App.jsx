import { useCallback, useEffect, useRef, useState } from "react";
import { ReloadIcon } from "@radix-ui/react-icons";
import { Button, Card, Skeleton, ToastProvider, TooltipProvider } from "../ds/index.jsx";
import { formatValue } from "../lib/format.js";
import { apiUrl, request } from "../lib/api.js";
import { formatMetric, metricLabel } from "../lib/format.js";
import AppHeader, { LogoMark } from "./AppHeader.jsx";
import ModelPanel from "./ModelPanel.jsx";
import PredictPanel from "./PredictPanel.jsx";
import ResultPanel from "./ResultPanel.jsx";

// Follows the OS theme until the user picks one with the toggle.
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
        /* storage unavailable */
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
        /* storage unavailable */
      }
      return next;
    });
  return [theme, toggle];
}

function LoadingState() {
  return (
    <div className="app-workspace" aria-busy="true">
      <Card className="app-loading">
        <Skeleton height={20} className="app-loading__title" />
        <div className="app-fields">
          {Array.from({ length: 4 }, (_, i) => (
            <Skeleton key={i} height={62} />
          ))}
        </div>
      </Card>
      <div className="app-side">
        <Skeleton height={220} />
        <Skeleton height={260} />
      </div>
    </div>
  );
}

function OfflineState({ onRetry, message }) {
  return (
    <Card className="app-offline">
      <p className="app-eyebrow app-eyebrow--danger">Connection</p>
      <h2>We can’t reach the API</h2>
      <p className="app-muted">{message}</p>
      <p className="app-muted">
        Start it from the project folder with <code>uvicorn main:app</code>, then retry.
      </p>
      <Button variant="outline" onClick={onRetry}>
        <ReloadIcon />
        Retry
      </Button>
    </Card>
  );
}

/* Docked summary for small screens: the prediction and the Predict action never leave the viewport. */
function ResultBar({ result, submitting, ready, failed }) {
  const data = result?.data;
  const top = data?.probabilities ? Math.max(...Object.values(data.probabilities)) : null;
  const scrollToResult = () => document.getElementById("result")?.scrollIntoView({ behavior: "smooth", block: "start" });
  let value = <span className="app-resultbar__value app-resultbar__value--empty">No prediction yet</span>;
  if (failed) value = <span className="app-resultbar__value app-resultbar__value--error">Prediction failed</span>;
  else if (data) value = <span className="app-resultbar__value">{formatValue(data.prediction)}</span>;
  return (
    <div className="app-resultbar" role="region" aria-label="Latest prediction">
      <button type="button" className="app-resultbar__summary" onClick={scrollToResult} disabled={!data && !failed}>
        <span className="app-eyebrow">Prediction</span>
        {value}
        {data && (
          <span className="app-resultbar__detail">
            {top !== null ? `${(top * 100).toFixed(1)}% confidence · ` : ""}
            {Math.round(result.elapsed)} ms · details
          </span>
        )}
      </button>
      <Button type="submit" form="predict-form" size="lg" loading={submitting} disabled={!ready}>
        {submitting ? "Predicting" : "Predict"}
      </Button>
    </div>
  );
}

function Hero({ info }) {
  const model = info?.model || {};
  const fields = info?.input_fields || [];
  const headline = Object.entries(model.metrics || {}).filter(([name]) => !name.includes(".")).slice(0, 3);
  return (
    <section className="app-hero">
      <div className="app-hero__copy">
        <p className="app-hero__meta">
          {[model.task && `${model.task.charAt(0).toUpperCase()}${model.task.slice(1)} model`, info?.version && `API v${info.version}`]
            .filter(Boolean)
            .reduce((acc, item, i) => (i ? [...acc, " · ", item] : [item]), [])}
        </p>
        <h1 className="app-hero__title">{info?.title || "Model playground"}</h1>
        <p className="app-hero__subtitle">
          {model.target ? (
            <>
              Predicts <span className="app-mono app-strong">{model.target}</span> from {fields.length} input
              {fields.length === 1 ? "" : "s"}. Try it below, or call <span className="app-mono">POST /predict</span> from your code.
            </>
          ) : (
            "Inference playground for this API."
          )}
        </p>
      </div>
      {headline.length > 0 && (
        <dl className="app-stats">
          {headline.map(([name, value]) => (
            <div key={name} className="app-stat">
              <dt className="app-stat__label">{metricLabel(name)}</dt>
              <dd className="app-stat__value">{formatMetric(name, value)}</dd>
            </div>
          ))}
        </dl>
      )}
    </section>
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
      setPredictError(err.status === 401 ? "Unauthorized: set a valid API key with the lock button in the header." : err.message);
    } finally {
      setSubmitting(false);
    }
  };

  const fields = info?.input_fields || [];

  return (
    <TooltipProvider>
      <ToastProvider>
        <div className={`app${info ? " app--with-bar" : ""}`}>
          <AppHeader title={info?.title || "mlplant"} status={status} theme={theme} onToggleTheme={toggleTheme} />
          <main className="app-container app-main">
            {status === "offline" && !info ? (
              <OfflineState onRetry={loadInfo} message={loadError} />
            ) : !info ? (
              <LoadingState />
            ) : (
              <>
                <Hero info={info} />
                <div className="app-workspace">
                  <div className="app-primary">
                    <PredictPanel
                      fields={fields}
                      freeForm={fields.length === 0}
                      ready={status === "ready"}
                      onPredict={predict}
                      submitting={submitting}
                      error={predictError || (status === "degraded" ? "The model is not loaded. Run `python train_pipeline.py`, then POST /reload." : "")}
                    />
                    <div className="app-model-slot">
                      <ModelPanel info={info} />
                    </div>
                  </div>
                  <aside className={`app-side${result ? "" : " app-side--empty"}`} id="result" aria-label="Prediction result">
                    <ResultPanel result={result} payload={lastPayload} />
                  </aside>
                </div>
                <ResultBar result={result} submitting={submitting} ready={status === "ready"} failed={Boolean(predictError)} />
              </>
            )}
          </main>
          <footer className="app-footer">
            <div className="app-container app-footer__inner">
              <span className="app-footer__brand">
                <LogoMark size={14} />
                Built with mlplant{info?.mlplant_version ? ` ${info.mlplant_version}` : ""}
              </span>
              <nav className="app-footer__links" aria-label="API references">
                <a href={apiUrl("/docs")} target="_blank" rel="noreferrer">Swagger</a>
                <a href={apiUrl("/redoc")} target="_blank" rel="noreferrer">ReDoc</a>
                <a href={apiUrl("/openapi.json")} target="_blank" rel="noreferrer">OpenAPI</a>
              </nav>
            </div>
          </footer>
        </div>
      </ToastProvider>
    </TooltipProvider>
  );
}
