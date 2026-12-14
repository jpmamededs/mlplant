import { useState } from "react";
import { ExternalLinkIcon, LockClosedIcon, LockOpen1Icon, MoonIcon, ReaderIcon, SunIcon } from "@radix-ui/react-icons";
import { Button, IconButton, Popover, TextField, Tooltip, useToast } from "../ds/index.jsx";
import { apiUrl, getApiKey, setApiKey } from "../lib/api.js";

// mlplant wordmark (assets/mlplant.svg): letters follow the text color, the tree uses the accent.
const WORDMARK_LETTERS = [
  "m0,81.36h23.52v11.86c1.34-1.77,2.81-3.46,4.41-5.07,1.6-1.61,3.38-3.04,5.34-4.29,1.96-1.25,4.15-2.23,6.58-2.96,2.42-.73,5.13-1.09,8.13-1.09,5.47,0,10.19,1.14,14.16,3.43,3.97,2.29,7.04,5.56,9.21,9.82,3.61-4.36,7.63-7.66,12.07-9.9,4.44-2.23,9.49-3.35,15.17-3.35,8.77,0,15.63,2.58,20.58,7.74,4.95,5.16,7.43,12.74,7.43,22.75v54.02h-23.53v-46.16c0-5.56-1.19-9.75-3.56-12.58-2.37-2.83-5.78-4.25-10.21-4.25s-7.92,1.42-10.45,4.25c-2.53,2.83-3.79,7.03-3.79,12.58v46.16h-23.53v-46.16c0-5.56-1.19-9.75-3.56-12.58-2.37-2.83-5.78-4.25-10.21-4.25s-7.92,1.42-10.45,4.25c-2.53,2.83-3.79,7.03-3.79,12.58v46.16H0v-82.96Z",
  "m144.25,51.33h23.53v112.98h-23.53V51.33Z",
  "m186.03,81.36h23.53v11.92c2.89-3.92,6.37-7.14,10.45-9.67,4.08-2.53,9.21-3.79,15.4-3.79,4.85,0,9.54.93,14.08,2.79,4.54,1.86,8.56,4.62,12.07,8.28,3.51,3.66,6.32,8.15,8.43,13.46,2.11,5.32,3.17,11.43,3.17,18.34v.31c0,6.91-1.06,13.03-3.17,18.34-2.12,5.32-4.9,9.8-8.36,13.46-3.46,3.66-7.46,6.42-11.99,8.28-4.54,1.86-9.29,2.79-14.24,2.79-6.29,0-11.48-1.24-15.55-3.71-4.08-2.48-7.51-5.36-10.29-8.67v74.61h-23.53V81.36Zm43.34,64.54c2.79,0,5.39-.54,7.82-1.62,2.42-1.08,4.57-2.63,6.42-4.64,1.86-2.01,3.33-4.41,4.41-7.2,1.08-2.79,1.62-5.93,1.62-9.44v-.31c0-3.4-.54-6.52-1.62-9.36-1.08-2.84-2.55-5.26-4.41-7.27-1.86-2.01-4-3.56-6.42-4.64-2.43-1.08-5.03-1.62-7.82-1.62s-5.39.54-7.82,1.62c-2.42,1.08-4.54,2.63-6.35,4.64-1.81,2.01-3.25,4.44-4.33,7.27-1.08,2.84-1.62,5.96-1.62,9.36v.31c0,3.4.54,6.53,1.62,9.36,1.08,2.84,2.53,5.26,4.33,7.27,1.8,2.01,3.92,3.56,6.35,4.64,2.42,1.08,5.03,1.62,7.82,1.62Z",
  "m287.71,51.33h23.53v112.98h-23.53V51.33Z",
  "m353.03,165.86c-3.92,0-7.61-.54-11.07-1.62-3.46-1.08-6.48-2.71-9.05-4.88-2.58-2.17-4.62-4.82-6.11-7.97-1.5-3.15-2.24-6.78-2.24-10.91v-.31c0-4.54.83-8.46,2.48-11.76,1.65-3.3,3.95-6.04,6.89-8.2,2.94-2.17,6.45-3.79,10.52-4.87,4.08-1.08,8.59-1.62,13.54-1.62,4.23,0,7.92.31,11.07.93,3.15.62,6.21,1.45,9.21,2.48v-1.39c0-4.95-1.5-8.72-4.49-11.3-2.99-2.58-7.43-3.87-13.31-3.87-4.54,0-8.54.39-11.99,1.16-3.46.77-7.1,1.88-10.91,3.33l-5.88-17.95c4.54-1.96,9.29-3.56,14.24-4.8,4.95-1.24,10.94-1.86,17.95-1.86,6.5,0,12.05.8,16.64,2.4,4.59,1.6,8.38,3.9,11.38,6.89,3.1,3.1,5.36,6.89,6.81,11.38,1.44,4.49,2.17,9.52,2.17,15.09v48.13h-22.75v-8.98c-2.89,3.2-6.35,5.75-10.37,7.66-4.02,1.91-8.93,2.86-14.7,2.86Zm7.12-16.25c5.57,0,10.03-1.34,13.39-4.02,3.35-2.68,5.03-6.19,5.03-10.52v-4.18c-2.07-.93-4.36-1.68-6.89-2.24-2.53-.57-5.24-.85-8.12-.85-5.06,0-9.03.98-11.92,2.94-2.89,1.96-4.33,4.8-4.33,8.51v.31c0,3.2,1.18,5.68,3.56,7.43,2.37,1.76,5.47,2.63,9.29,2.63Z",
  "m417.26,81.36h23.53v11.86c1.34-1.77,2.81-3.46,4.41-5.07,1.6-1.61,3.38-3.04,5.34-4.29,1.96-1.25,4.13-2.23,6.5-2.96,2.37-.73,5.05-1.09,8.05-1.09,8.98,0,15.91,2.73,20.82,8.2,4.9,5.47,7.35,13,7.35,22.6v53.71h-23.53v-46.16c0-5.56-1.24-9.75-3.71-12.58-2.48-2.83-5.99-4.25-10.52-4.25s-8.13,1.42-10.76,4.25c-2.63,2.83-3.95,7.03-3.95,12.58v46.16h-23.53v-82.96Z",
  "m537.82,165.71c-3.61,0-6.89-.39-9.83-1.16s-5.47-2.14-7.58-4.1c-2.12-1.96-3.77-4.51-4.95-7.66-1.19-3.15-1.78-7.14-1.78-11.99v-39.31h-9.91v-20.12h9.91v-21.2h23.53v21.2h19.5v20.12h-19.5v35.57c0,5.39,2.53,8.08,7.58,8.08,4.13,0,7.99-1.03,11.61-3.1v18.88c-2.48,1.45-5.21,2.61-8.2,3.48-2.99.88-6.45,1.32-10.37,1.32Z",
];
const WORDMARK_TREE = "m643.46,75.3c14.02-6.66,23.51-21.31,22.54-38.07-1.13-19.69-16.95-35.74-36.62-37.13-23.15-1.64-42.43,16.66-42.43,39.46,0,15.77,9.23,29.38,22.59,35.73,4.84,2.3,7.81,7.3,7.81,12.65v8.06h-28.73v51.59c0,10.09,8.18,18.28,18.28,18.28h39.23c10.09,0,18.28-8.18,18.28-18.28v-51.59h-28.73v-8.1c0-5.34,2.97-10.31,7.79-12.6Z";

// The artwork spans y 0–228.09; the letters sit on a baseline at y 164.31 and the "p" descends below.
// The viewBox ends exactly on that baseline (the descender is drawn with overflow: visible), so the
// SVG's bottom edge IS the text baseline and flex baseline alignment lines it up with the title.
// 4 units of top margin keep the tree glyph's curve from being clipped.
const WORDMARK_TOP = -4;
const WORDMARK_BASELINE = 164.31;

export function Wordmark({ height = 19 }) {
  return (
    <svg
      viewBox={`0 ${WORDMARK_TOP} 666.07 ${WORDMARK_BASELINE - WORDMARK_TOP}`}
      height={height}
      className="app-wordmark"
      role="img"
      aria-label="mlplant"
    >
      <g fill="currentColor">
        {WORDMARK_LETTERS.map((d) => (
          <path key={d.slice(0, 12)} d={d} />
        ))}
      </g>
      <path d={WORDMARK_TREE} className="app-wordmark__tree" />
    </svg>
  );
}

export function LogoMark({ size = 18 }) {
  return (
    <svg viewBox="0 0 79.12 165.86" height={size} aria-hidden="true" fill="currentColor">
      <path d="m56.51,75.3c14.02-6.66,23.51-21.31,22.54-38.07C77.92,17.55,62.1,1.49,42.43.1,19.29-1.53,0,16.76,0,39.56c0,15.77,9.23,29.38,22.59,35.73,4.84,2.3,7.81,7.3,7.81,12.65v8.06H1.67v51.59c0,10.09,8.18,18.28,18.28,18.28h39.23c10.09,0,18.28-8.18,18.28-18.28v-51.59h-28.73v-8.1c0-5.34,2.97-10.31,7.79-12.6Z" />
    </svg>
  );
}

const STATUS = {
  ready: { label: "Ready", hint: "The model is loaded and serving predictions." },
  degraded: { label: "Not loaded", hint: "Run train_pipeline.py, then POST /reload." },
  offline: { label: "Offline", hint: "The API cannot be reached." },
  loading: { label: "Connecting", hint: "Checking the API…" },
};

function StatusText({ status }) {
  const s = STATUS[status] || STATUS.loading;
  return (
    <Tooltip content={s.hint}>
      <span className={`app-status app-status--${status}`} role="status" aria-live="polite" tabIndex={0}>
        {s.label}
      </span>
    </Tooltip>
  );
}

function ApiKeyPopover() {
  const toast = useToast();
  const [open, setOpen] = useState(false);
  const [value, setValue] = useState(getApiKey());
  const hasKey = Boolean(getApiKey());

  const save = (next) => {
    setApiKey(next);
    setValue(next);
    setOpen(false);
    toast(next ? "API key saved in this browser" : "API key removed");
  };

  return (
    <Popover
      open={open}
      onOpenChange={setOpen}
      trigger={
        <IconButton label={hasKey ? "API key set" : "API key"} className={hasKey ? "app-key--set" : undefined}>
          {hasKey ? <LockClosedIcon /> : <LockOpen1Icon />}
        </IconButton>
      }
    >
      <form
        className="app-key"
        onSubmit={(event) => {
          event.preventDefault();
          save(value.trim());
        }}
      >
        <div>
          <p className="app-key__title">API key</p>
          <p className="app-key__text">
            Sent as <code>X-API-Key</code> when the server sets <code>MLPLANT_API_KEY</code>. Stored in this browser only.
          </p>
        </div>
        <TextField
          type="password"
          mono
          autoComplete="off"
          value={value}
          onChange={(event) => setValue(event.target.value)}
          placeholder="Leave empty if not required"
          aria-label="API key"
        />
        <div className="app-key__actions">
          <Button type="button" variant="ghost" size="sm" onClick={() => save("")}>
            Remove
          </Button>
          <Button type="submit" size="sm">
            Save key
          </Button>
        </div>
      </form>
    </Popover>
  );
}

export default function AppHeader({ title, status, theme, onToggleTheme }) {
  return (
    <header className="app-header">
      <div className="app-container app-header__inner">
        <a href="/" className="app-brand" aria-label={`mlplant | ${title}`}>
          <Wordmark />
          <span className="app-brand__divider" aria-hidden="true" />
          <span className="app-brand__title">{title}</span>
        </a>
        <nav className="app-header__actions" aria-label="Toolbar">
          <StatusText status={status} />
          <Button asChild variant="ghost" size="sm" className="app-header__docs">
            <a href={apiUrl("/docs")} target="_blank" rel="noreferrer">
              <ReaderIcon />
              <span className="app-hide-mobile">API docs</span>
              <ExternalLinkIcon className="app-hide-mobile" />
            </a>
          </Button>
          <ApiKeyPopover />
          <IconButton label={theme === "dark" ? "Light theme" : "Dark theme"} onClick={onToggleTheme}>
            {theme === "dark" ? <SunIcon /> : <MoonIcon />}
          </IconButton>
        </nav>
      </div>
    </header>
  );
}
