import { Card, CardHeader, Disclosure } from "../ds/index.jsx";
import { formatMetric, metricLabel, timeAgo } from "../lib/format.js";

const CONTRACT = {
  "training-data": "learned from training data",
  "predict-signature": "from the predict() signature",
  "notebook-code": "inferred from notebook code",
};

function Fact({ label, children }) {
  return (
    <div className="app-fact">
      <dt className="app-fact__label">{label}</dt>
      <dd className="app-fact__value">{children}</dd>
    </div>
  );
}

export default function ModelPanel({ info }) {
  const model = info?.model || {};
  const extra = Object.entries(model.metrics || {}).filter(([name]) => name.includes("."));

  return (
    <Card className="app-model">
      <CardHeader title="Model card" description="What is loaded and what it expects" />
      <dl className="app-facts">
        {model.estimator && (
          <Fact label="Estimator">
            <span className="app-mono">{model.name}</span>
            <span className="app-muted"> · {model.estimator}</span>
          </Fact>
        )}
        {model.target && (
          <Fact label="Target">
            <span className="app-mono">{model.target}</span>
            {model.classes?.length ? <span className="app-muted"> · {model.classes.length} classes</span> : null}
          </Fact>
        )}
        {model.feature_columns?.length ? (
          <Fact label="Features">
            {model.feature_columns.length} model columns
          </Fact>
        ) : null}
        <Fact label="Contract">
          {info?.input_fields?.length ?? 0} inputs, {CONTRACT[info?.contract_source] || info?.contract_source || "unknown"}
        </Fact>
        {model.training_rows ? (
          <Fact label="Data">
            {model.training_rows.toLocaleString("en")} train · {(model.validation_rows || 0).toLocaleString("en")} validation
          </Fact>
        ) : null}
        {model.trained_at && (
          <Fact label="Trained">
            <time dateTime={model.trained_at} title={model.trained_at}>{timeAgo(model.trained_at)}</time>
          </Fact>
        )}
      </dl>
      {extra.length > 0 && (
        <div className="app-model__extra">
          <Disclosure summary={`Notebook metrics (${extra.length})`}>
            <dl className="app-metric-list">
              {extra.map(([name, value]) => (
                <div key={name} className="app-metric-list__row">
                  <dt>{metricLabel(name)}</dt>
                  <dd>{formatMetric(name, value)}</dd>
                </div>
              ))}
            </dl>
          </Disclosure>
        </div>
      )}
    </Card>
  );
}
