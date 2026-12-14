import { useEffect, useMemo, useState } from "react";
import { AlertCircle, Braces, ListChecks, Loader2, RotateCcw, Sparkles, Zap } from "lucide-react";
import FieldInput from "./FieldInput.jsx";

function emptyValues(fields) {
  return Object.fromEntries(fields.map((f) => [f.name, f.type === "bool" ? false : ""]));
}

function exampleValues(fields) {
  return Object.fromEntries(
    fields.map((f) => {
      const value = f.example ?? f.default;
      if (f.type === "bool") return [f.name, Boolean(value)];
      return [f.name, value === null || value === undefined ? "" : String(value)];
    }),
  );
}

/** Convert form strings into a typed payload; returns { payload, errors }. */
function toPayload(fields, values) {
  const payload = {};
  const errors = {};
  for (const field of fields) {
    const raw = values[field.name];
    if (field.type === "bool") {
      payload[field.name] = Boolean(raw);
      continue;
    }
    if (raw === "" || raw === null || raw === undefined) {
      if (field.required) errors[field.name] = "Required";
      else payload[field.name] = null;
      continue;
    }
    if (field.type === "int") {
      const n = Number(raw);
      if (!Number.isInteger(n)) errors[field.name] = "Must be a whole number";
      else payload[field.name] = n;
    } else if (field.type === "float") {
      const n = Number(raw);
      if (!Number.isFinite(n)) errors[field.name] = "Must be a number";
      else payload[field.name] = n;
    } else {
      payload[field.name] = String(raw);
    }
  }
  return { payload, errors };
}

function Segmented({ value, onChange, options }) {
  return (
    <div className="inline-flex rounded-lg bg-zinc-100 p-0.5 dark:bg-zinc-800/70" role="tablist">
      {options.map(({ id, label, icon: Icon }) => (
        <button
          key={id}
          type="button"
          role="tab"
          aria-selected={value === id}
          onClick={() => onChange(id)}
          className={`inline-flex h-8 cursor-pointer items-center gap-1.5 rounded-md px-3 text-xs font-medium transition ${
            value === id
              ? "bg-white text-zinc-900 shadow-sm dark:bg-zinc-700 dark:text-zinc-50"
              : "text-zinc-500 hover:text-zinc-800 dark:hover:text-zinc-200"
          }`}
        >
          <Icon className="size-3.5" />
          {label}
        </button>
      ))}
    </div>
  );
}

export default function PredictCard({ fields, freeForm, ready, onPredict, submitting, error }) {
  const [mode, setMode] = useState(freeForm ? "json" : "form");
  const [values, setValues] = useState(() => exampleValues(fields));
  const [json, setJson] = useState("{}");
  const [fieldErrors, setFieldErrors] = useState({});
  const [localError, setLocalError] = useState("");

  const signature = useMemo(() => fields.map((f) => f.name).join("|"), [fields]);
  useEffect(() => {
    const initial = exampleValues(fields);
    setValues(initial);
    setJson(JSON.stringify(toPayload(fields, initial).payload, null, 2));
    setFieldErrors({});
    if (freeForm) setMode("json");
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [signature, freeForm]);

  const switchMode = (next) => {
    setLocalError("");
    if (next === "json" && mode === "form") {
      setJson(JSON.stringify(toPayload(fields, values).payload, null, 2));
    }
    if (next === "form" && mode === "json") {
      try {
        const parsed = JSON.parse(json || "{}");
        setValues((prev) => ({
          ...prev,
          ...Object.fromEntries(
            fields.filter((f) => f.name in parsed).map((f) => [f.name, f.type === "bool" ? Boolean(parsed[f.name]) : parsed[f.name] ?? ""]),
          ),
        }));
      } catch (err) {
        setLocalError(`Invalid JSON: ${err.message}`);
        return;
      }
    }
    setMode(next);
  };

  const submit = (event) => {
    event?.preventDefault();
    setLocalError("");
    if (mode === "json") {
      let parsed;
      try {
        parsed = JSON.parse(json || "{}");
      } catch (err) {
        setLocalError(`Invalid JSON: ${err.message}`);
        return;
      }
      if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) {
        setLocalError("The payload must be a JSON object.");
        return;
      }
      onPredict(parsed);
      return;
    }
    const { payload, errors } = toPayload(fields, values);
    setFieldErrors(errors);
    if (Object.keys(errors).length === 0) onPredict(payload);
  };

  const fill = (next) => {
    setValues(next);
    setFieldErrors({});
    setJson(JSON.stringify(toPayload(fields, next).payload, null, 2));
  };

  const message = localError || error;

  return (
    <form
      onSubmit={submit}
      onKeyDown={(event) => {
        if ((event.metaKey || event.ctrlKey) && event.key === "Enter") submit(event);
      }}
      className="card flex min-w-0 flex-col"
      noValidate
    >
      <div className="flex flex-wrap items-center gap-3 border-b border-zinc-200/70 px-4 py-3 sm:px-5 dark:border-zinc-800/70">
        <div className="mr-auto">
          <h2 className="text-sm font-semibold">Input</h2>
          <p className="text-xs text-zinc-500">
            {freeForm ? "No contract yet — send any JSON object." : `${fields.length} feature${fields.length === 1 ? "" : "s"} expected by the model`}
          </p>
        </div>
        {!freeForm && (
          <Segmented
            value={mode}
            onChange={switchMode}
            options={[
              { id: "form", label: "Form", icon: ListChecks },
              { id: "json", label: "JSON", icon: Braces },
            ]}
          />
        )}
      </div>

      <div className="flex-1 px-4 py-5 sm:px-5">
        {mode === "form" ? (
          <div className="grid gap-x-4 gap-y-5 sm:grid-cols-2">
            {fields.map((field) => (
              <FieldInput
                key={field.name}
                field={field}
                value={values[field.name]}
                error={fieldErrors[field.name]}
                onChange={(value) => {
                  setValues((prev) => ({ ...prev, [field.name]: value }));
                  if (fieldErrors[field.name]) setFieldErrors(({ [field.name]: _, ...rest }) => rest);
                }}
              />
            ))}
          </div>
        ) : (
          <textarea
            className="input h-72 resize-y py-3 font-mono text-[13px] leading-relaxed"
            spellCheck={false}
            value={json}
            onChange={(event) => setJson(event.target.value)}
            aria-label="JSON payload"
          />
        )}

        {message && (
          <div role="alert" className="animate-fade-in mt-5 flex gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-3 text-sm text-rose-800 dark:border-rose-500/30 dark:bg-rose-500/10 dark:text-rose-300">
            <AlertCircle className="mt-0.5 size-4 shrink-0" />
            <p className="whitespace-pre-line break-words">{message}</p>
          </div>
        )}
      </div>

      <div className="flex flex-wrap items-center gap-2 border-t border-zinc-200/70 px-4 py-3 sm:px-5 dark:border-zinc-800/70">
        {!freeForm && (
          <>
            <button type="button" className="btn-ghost" onClick={() => fill(exampleValues(fields))}>
              <Sparkles className="size-4" />
              Example
            </button>
            <button type="button" className="btn-ghost" onClick={() => fill(emptyValues(fields))}>
              <RotateCcw className="size-4" />
              Clear
            </button>
          </>
        )}
        <span className="ml-auto hidden text-xs text-zinc-400 md:inline">Ctrl + Enter</span>
        <button type="submit" className="btn-primary w-full sm:w-auto" disabled={submitting || !ready}>
          {submitting ? <Loader2 className="size-4 animate-spin" /> : <Zap className="size-4" />}
          {submitting ? "Predicting…" : "Predict"}
        </button>
      </div>
    </form>
  );
}
