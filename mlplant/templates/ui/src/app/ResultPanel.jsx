import { useState } from "react";
import { CheckIcon, CopyIcon } from "@radix-ui/react-icons";
import { Card, CodeBlock, IconButton, Meter, SegmentedTabs, TabPanel, useToast } from "../ds/index.jsx";
import { apiUrl } from "../lib/api.js";
import { formatValue } from "../lib/format.js";

function CopyButton({ text }) {
  const toast = useToast();
  const [copied, setCopied] = useState(false);
  return (
    <IconButton
      label={copied ? "Copied" : "Copy"}
      onClick={async () => {
        try {
          await navigator.clipboard.writeText(text);
          setCopied(true);
          toast("Copied to clipboard");
          setTimeout(() => setCopied(false), 1400);
        } catch {
          toast("Clipboard is not available", "danger");
        }
      }}
    >
      {copied ? <CheckIcon /> : <CopyIcon />}
    </IconButton>
  );
}

function Probabilities({ probabilities, prediction }) {
  const entries = Object.entries(probabilities).sort((a, b) => b[1] - a[1]).slice(0, 8);
  return (
    <ul className="app-probs">
      {entries.map(([label, p]) => {
        const top = String(label) === String(prediction);
        return (
          <li key={label} className="app-probs__row" data-top={top || undefined}>
            <div className="app-probs__labels">
              <span className="app-probs__name">{label}</span>
              <span className="app-probs__value">{(p * 100).toFixed(1)}%</span>
            </div>
            <Meter value={p} label={`${label} probability`} emphasis={top} />
          </li>
        );
      })}
    </ul>
  );
}

export default function ResultPanel({ result, payload }) {
  const [tab, setTab] = useState("response");

  if (!result) {
    return (
      <Card className="app-result app-result--empty" aria-live="polite">
        <div className="app-empty">
          <p className="app-eyebrow">Prediction</p>
          <p className="app-empty__title">No prediction yet</p>
          <p className="app-empty__text">The form is pre-filled with a real training example. Press Predict to score it.</p>
        </div>
      </Card>
    );
  }

  const { data, elapsed, serverMs } = result;
  const curl = `curl -X POST ${apiUrl("/predict")} \\\n  -H "Content-Type: application/json" \\\n  -d '${JSON.stringify(payload).replace(/'/g, "'\\''")}'`;
  const response = JSON.stringify(data, null, 2);

  return (
    <Card className="app-result" aria-live="polite">
      <div className="app-result__hero">
        <p className="app-eyebrow">Prediction</p>
        <p className="app-result__value">{formatValue(data.prediction)}</p>
        <div className="app-result__meta">
          {data.model && <span className="app-mono">{data.model}</span>}
          <span className="app-result__latency">
            {Math.round(elapsed)} ms{serverMs ? ` (server ${serverMs.toFixed(1)} ms)` : ""}
          </span>
        </div>
      </div>

      {data.probabilities && (
        <div className="app-result__section">
          <p className="app-section-title">Class probabilities</p>
          <Probabilities probabilities={data.probabilities} prediction={data.prediction} />
        </div>
      )}

      <div className="app-result__section">
        <SegmentedTabs
          value={tab}
          onValueChange={setTab}
          label="Request details"
          items={[
            { value: "response", label: "Response" },
            { value: "curl", label: "cURL" },
          ]}
        >
          <div className="app-result__copy">
            <CopyButton text={tab === "response" ? response : curl} />
          </div>
          <TabPanel value="response" className="app-tabpanel">
            <CodeBlock maxHeight={200}>{response}</CodeBlock>
          </TabPanel>
          <TabPanel value="curl" className="app-tabpanel">
            <CodeBlock maxHeight={200}>{curl}</CodeBlock>
          </TabPanel>
        </SegmentedTabs>
      </div>
    </Card>
  );
}
