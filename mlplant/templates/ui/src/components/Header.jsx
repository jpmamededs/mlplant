import { useEffect, useRef, useState } from "react";
import { BookOpen, KeyRound, Moon, Sun } from "lucide-react";
import { apiUrl, getApiKey, setApiKey } from "../lib/api.js";

export function LogoMark({ className = "size-5" }) {
  return (
    <svg viewBox="0 0 79.12 165.86" className={className} aria-hidden="true" fill="currentColor">
      <path d="m56.51,75.3c14.02-6.66,23.51-21.31,22.54-38.07C77.92,17.55,62.1,1.49,42.43.1,19.29-1.53,0,16.76,0,39.56c0,15.77,9.23,29.38,22.59,35.73,4.84,2.3,7.81,7.3,7.81,12.65v8.06H1.67v51.59c0,10.09,8.18,18.28,18.28,18.28h39.23c10.09,0,18.28-8.18,18.28-18.28v-51.59h-28.73v-8.1c0-5.34,2.97-10.31,7.79-12.6Z" />
    </svg>
  );
}

const STATUS = {
  ready: { label: "Ready", dot: "bg-emerald-500", ring: "bg-emerald-500/40", text: "text-emerald-700 dark:text-emerald-400" },
  degraded: { label: "Model not loaded", dot: "bg-amber-500", ring: "bg-amber-500/40", text: "text-amber-700 dark:text-amber-400" },
  offline: { label: "Offline", dot: "bg-rose-500", ring: "bg-rose-500/40", text: "text-rose-700 dark:text-rose-400" },
  loading: { label: "Connecting", dot: "bg-zinc-400", ring: "bg-zinc-400/40", text: "text-zinc-500" },
};

export function StatusPill({ status }) {
  const s = STATUS[status] || STATUS.loading;
  return (
    <span className={`chip ${s.text}`} role="status" aria-live="polite">
      <span className="relative flex size-2">
        {status === "ready" && <span className={`absolute inline-flex size-full animate-ping rounded-full ${s.ring}`} />}
        <span className={`relative inline-flex size-2 rounded-full ${s.dot}`} />
      </span>
      <span className="hidden sm:inline">{s.label}</span>
    </span>
  );
}

function ApiKeyButton() {
  const [open, setOpen] = useState(false);
  const [value, setValue] = useState(getApiKey());
  const ref = useRef(null);

  useEffect(() => {
    if (!open) return undefined;
    const close = (event) => {
      if (ref.current && !ref.current.contains(event.target)) setOpen(false);
    };
    const onKey = (event) => event.key === "Escape" && setOpen(false);
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", close);
      document.removeEventListener("keydown", onKey);
    };
  }, [open]);

  const hasKey = Boolean(getApiKey());
  return (
    <div className="relative" ref={ref}>
      <button
        type="button"
        className={`btn-ghost size-9 px-0 ${hasKey ? "text-brand-600 dark:text-brand-400" : ""}`}
        onClick={() => setOpen((v) => !v)}
        aria-label="API key"
        aria-expanded={open}
        title="API key"
      >
        <KeyRound className="size-4" />
      </button>
      {open && (
        <form
          className="card animate-fade-in absolute right-0 z-30 mt-2 w-72 space-y-3 p-4"
          onSubmit={(event) => {
            event.preventDefault();
            setApiKey(value.trim());
            setOpen(false);
          }}
        >
          <div>
            <p className="text-sm font-semibold">API key</p>
            <p className="mt-0.5 text-xs text-zinc-500">
              Sent as <code className="font-mono">X-API-Key</code>. Stored in this browser only.
            </p>
          </div>
          <input
            className="input font-mono"
            type="password"
            autoComplete="off"
            value={value}
            onChange={(event) => setValue(event.target.value)}
            placeholder="Leave empty if not required"
          />
          <div className="flex justify-end gap-2">
            <button type="button" className="btn-ghost" onClick={() => { setValue(""); setApiKey(""); setOpen(false); }}>
              Clear
            </button>
            <button type="submit" className="btn bg-zinc-900 text-white hover:bg-zinc-800 dark:bg-zinc-100 dark:text-zinc-900 dark:hover:bg-white">
              Save
            </button>
          </div>
        </form>
      )}
    </div>
  );
}

export default function Header({ title, status, theme, onToggleTheme }) {
  return (
    <header className="sticky top-0 z-20 border-b border-zinc-200/70 bg-zinc-50/75 backdrop-blur-xl dark:border-zinc-800/70 dark:bg-zinc-950/70">
      <div className="mx-auto flex h-14 max-w-6xl items-center gap-3 px-4 sm:px-6">
        <a href="/" className="flex min-w-0 items-center gap-2.5" aria-label={title}>
          <span className="grid size-8 shrink-0 place-items-center rounded-lg bg-brand-600 text-white shadow-sm shadow-brand-600/30">
            <LogoMark className="h-5 w-auto" />
          </span>
          <span className="truncate text-sm font-semibold tracking-tight">{title}</span>
        </a>
        <div className="ml-auto flex items-center gap-1 sm:gap-2">
          <StatusPill status={status} />
          <a className="btn-ghost" href={apiUrl("/docs")} target="_blank" rel="noreferrer" title="API reference">
            <BookOpen className="size-4" />
            <span className="hidden sm:inline">API docs</span>
          </a>
          <ApiKeyButton />
          <button
            type="button"
            className="btn-ghost size-9 px-0"
            onClick={onToggleTheme}
            aria-label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
            title="Toggle theme"
          >
            {theme === "dark" ? <Sun className="size-4" /> : <Moon className="size-4" />}
          </button>
        </div>
      </div>
    </header>
  );
}
