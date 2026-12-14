import { Boxes, Clock, Database, Gauge, Layers, Target } from "lucide-react";
import { formatMetric, metricLabel, timeAgo } from "../lib/format.js";

const CONTRACT = {
  "training-data": "learned from training data",
  "predict-signature": "from the predict() signature",
  "notebook-code": "inferred from notebook code",
};

function Row({ icon: Icon, label, children }) {
  return (
    <div className="flex items-start gap-3 py-2.5">
      <Icon className="mt-0.5 size-4 shrink-0 text-zinc-400" />
      <span className="w-24 shrink-0 text-xs text-zinc-500">{label}</span>
      <span className="min-w-0 flex-1 break-words text-sm">{children}</span>
    </div>
  );
}

export default function ModelCard({ info }) {
  const model = info?.model || {};
  const metrics = Object.entries(model.metrics || {});
  const primary = metrics.filter(([name]) => !name.includes(".")).slice(0, 4);
  const extra = metrics.filter(([name]) => name.includes("."));

  return (
    <section className="card p-5">
      <div className="mb-3 flex items-center justify-between gap-2">
        <h2 className="text-sm font-semibold">Model</h2>
        {model.task && <span className="chip capitalize">{model.task}</span>}
      </div>

      {primary.length > 0 && (
        <div className="mb-2 grid grid-cols-2 gap-2">
          {primary.map(([name, value]) => (
            <div key={name} className="rounded-xl bg-zinc-50 px-3 py-2.5 dark:bg-zinc-800/50">
              <p className="truncate text-[11px] uppercase tracking-wide text-zinc-500">{metricLabel(name)}</p>
              <p className="font-mono text-lg font-semibold tabular-nums">{formatMetric(name, value)}</p>
            </div>
          ))}
        </div>
      )}

      <div className="divide-y divide-zinc-100 dark:divide-zinc-800">
        {model.estimator && (
          <Row icon={Boxes} label="Estimator">
            <span className="font-mono">{model.name}</span>
            <span className="text-zinc-500"> · {model.estimator}</span>
          </Row>
        )}
        {model.target && (
          <Row icon={Target} label="Target">
            <span className="font-mono">{model.target}</span>
            {model.classes?.length ? <span className="text-zinc-500"> · {model.classes.length} classes</span> : null}
          </Row>
        )}
        {model.feature_columns?.length ? (
          <Row icon={Layers} label="Features">
            {model.feature_columns.length} model columns
          </Row>
        ) : null}
        <Row icon={Database} label="Contract">
          {info?.input_fields?.length ?? 0} inputs · {CONTRACT[info?.contract_source] || info?.contract_source || "—"}
        </Row>
        {model.training_rows ? (
          <Row icon={Gauge} label="Data">
            {model.training_rows.toLocaleString()} train / {(model.validation_rows || 0).toLocaleString()} validation rows
          </Row>
        ) : null}
        {model.trained_at && (
          <Row icon={Clock} label="Trained">
            <time dateTime={model.trained_at} title={model.trained_at}>{timeAgo(model.trained_at)}</time>
          </Row>
        )}
      </div>

      {extra.length > 0 && (
        <details className="group mt-2 text-sm">
          <summary className="cursor-pointer list-none text-xs font-medium text-zinc-500 hover:text-zinc-800 dark:hover:text-zinc-200">
            <span className="group-open:hidden">Show notebook metrics ({extra.length})</span>
            <span className="hidden group-open:inline">Hide notebook metrics</span>
          </summary>
          <dl className="mt-2 grid grid-cols-2 gap-x-4 gap-y-1">
            {extra.map(([name, value]) => (
              <div key={name} className="flex justify-between gap-2">
                <dt className="truncate text-xs text-zinc-500">{metricLabel(name)}</dt>
                <dd className="font-mono text-xs tabular-nums">{formatMetric(name, value)}</dd>
              </div>
            ))}
          </dl>
        </details>
      )}
    </section>
  );
}
