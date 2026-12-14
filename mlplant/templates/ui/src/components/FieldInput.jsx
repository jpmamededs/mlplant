import { ChevronDown } from "lucide-react";
import { formatRange } from "../lib/format.js";

const TYPE_BADGE = {
  float: "number",
  int: "integer",
  bool: "yes / no",
  str: "text",
};

export default function FieldInput({ field, value, error, onChange }) {
  const id = `field-${field.name.replace(/[^a-z0-9]+/gi, "-")}`;
  const range = formatRange(field);
  const describedBy = error ? `${id}-error` : range ? `${id}-hint` : undefined;
  const invalid = error ? "border-rose-400 focus:border-rose-500 focus:ring-rose-500/15 dark:border-rose-500/60" : "";

  let control;
  if (field.type === "bool") {
    const checked = value === true;
    control = (
      <button
        id={id}
        type="button"
        role="switch"
        aria-checked={checked}
        onClick={() => onChange(!checked)}
        className={`relative inline-flex h-6 w-11 shrink-0 cursor-pointer items-center rounded-full transition focus-visible:ring-4 focus-visible:ring-brand-500/25 ${
          checked ? "bg-brand-600" : "bg-zinc-300 dark:bg-zinc-700"
        }`}
      >
        <span className={`inline-block size-5 rounded-full bg-white shadow transition ${checked ? "translate-x-5.5" : "translate-x-0.5"}`} />
      </button>
    );
  } else if (field.choices?.length) {
    control = (
      <div className="relative">
        <select
          id={id}
          className={`input cursor-pointer appearance-none pr-9 ${invalid}`}
          value={value ?? ""}
          onChange={(event) => onChange(event.target.value)}
          aria-invalid={Boolean(error)}
          aria-describedby={describedBy}
        >
          <option value="">{field.required ? "Select…" : "— none —"}</option>
          {field.choices.map((choice) => (
            <option key={String(choice)} value={String(choice)}>
              {String(choice)}
            </option>
          ))}
        </select>
        <ChevronDown className="pointer-events-none absolute top-1/2 right-3 size-4 -translate-y-1/2 text-zinc-400" />
      </div>
    );
  } else {
    const numeric = field.type === "int" || field.type === "float";
    control = (
      <input
        id={id}
        className={`input ${numeric ? "font-mono tabular-nums" : ""} ${invalid}`}
        type={numeric ? "number" : "text"}
        inputMode={numeric ? (field.type === "int" ? "numeric" : "decimal") : undefined}
        step={field.type === "int" ? 1 : "any"}
        value={value ?? ""}
        placeholder={field.example !== null && field.example !== undefined ? `e.g. ${field.example}` : field.required ? "required" : "optional"}
        onChange={(event) => onChange(event.target.value)}
        aria-invalid={Boolean(error)}
        aria-describedby={describedBy}
      />
    );
  }

  return (
    <div className="min-w-0 space-y-1.5">
      <div className="flex items-baseline justify-between gap-2">
        <label htmlFor={id} className="truncate font-mono text-[13px] font-medium text-zinc-800 dark:text-zinc-200" title={field.description || field.name}>
          {field.name}
          {field.required && <span className="ml-0.5 text-brand-600">*</span>}
        </label>
        <span className="shrink-0 text-[11px] uppercase tracking-wide text-zinc-400">{TYPE_BADGE[field.type] || field.type}</span>
      </div>
      {control}
      {error ? (
        <p id={`${id}-error`} className="text-xs text-rose-600 dark:text-rose-400">{error}</p>
      ) : range ? (
        <p id={`${id}-hint`} className="text-xs text-zinc-400">Training range {range}</p>
      ) : null}
    </div>
  );
}
