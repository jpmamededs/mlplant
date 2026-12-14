import { useEffect, useMemo, useState } from "react";
import { CodeIcon, LightningBoltIcon, ListBulletIcon, MagicWandIcon, ResetIcon } from "@radix-ui/react-icons";
import { Button, Callout, Card, CardHeader, Field, Kbd, SegmentedTabs, Select, Switch, TabPanel, TextArea, TextField } from "../ds/index.jsx";
import { formatRange } from "../lib/format.js";

const TYPE_LABEL = { float: "number", int: "integer", bool: "boolean", str: "text" };

const fieldId = (name) => `field-${name.replace(/[^a-z0-9]+/gi, "-")}`;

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

/** Form strings → typed payload. Returns { payload, errors }. */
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
    if (field.type === "int" || field.type === "float") {
      const n = Number(String(raw).replace(",", "."));
      if (!Number.isFinite(n)) errors[field.name] = "Enter a number";
      else if (field.type === "int" && !Number.isInteger(n)) errors[field.name] = "Enter a whole number";
      else payload[field.name] = n;
    } else {
      payload[field.name] = String(raw);
    }
  }
  return { payload, errors };
}

function FieldControl({ field, value, error, onChange }) {
  const id = fieldId(field.name);
  const range = formatRange(field);
  const describedBy = error || range ? `${id}-message` : undefined;
  let control;

  if (field.type === "bool") {
    control = <Switch id={id} checked={value === true} onCheckedChange={onChange} label={value ? "Yes" : "No"} />;
  } else if (field.choices?.length) {
    control = (
      <Select
        id={id}
        value={value}
        onValueChange={onChange}
        options={field.choices}
        invalid={Boolean(error)}
        allowEmpty={!field.required}
        placeholder={field.required ? "Select a value" : "None"}
      />
    );
  } else {
    const numeric = field.type === "int" || field.type === "float";
    control = (
      <TextField
        id={id}
        mono={numeric}
        inputMode={numeric ? (field.type === "int" ? "numeric" : "decimal") : undefined}
        value={value ?? ""}
        placeholder={field.example != null ? String(field.example) : field.required ? "Required" : "Optional"}
        onChange={(event) => onChange(event.target.value)}
        invalid={Boolean(error)}
        aria-describedby={describedBy}
        autoComplete="off"
        spellCheck={false}
      />
    );
  }

  return (
    <Field
      id={id}
      label={field.name}
      required={field.required}
      meta={TYPE_LABEL[field.type] || field.type}
      hint={range ? `Trained on ${range}` : field.choices?.length ? `${field.choices.length} known values` : null}
      error={error}
    >
      {control}
    </Field>
  );
}

export default function PredictPanel({ fields, freeForm, ready, onPredict, submitting, error }) {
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

  const changeMode = (next) => {
    setLocalError("");
    if (next === "json") {
      setJson(JSON.stringify(toPayload(fields, values).payload, null, 2));
    } else {
      try {
        const parsed = JSON.parse(json || "{}");
        setValues((prev) => ({
          ...prev,
          ...Object.fromEntries(
            fields
              .filter((f) => f.name in parsed)
              .map((f) => [f.name, f.type === "bool" ? Boolean(parsed[f.name]) : parsed[f.name] == null ? "" : String(parsed[f.name])]),
          ),
        }));
      } catch (err) {
        setLocalError(`The JSON is not valid: ${err.message}`);
        return;
      }
    }
    setMode(next);
  };

  const fill = (next) => {
    setValues(next);
    setFieldErrors({});
    setLocalError("");
    setJson(JSON.stringify(toPayload(fields, next).payload, null, 2));
  };

  const submit = (event) => {
    event?.preventDefault();
    setLocalError("");
    if (mode === "json") {
      let parsed;
      try {
        parsed = JSON.parse(json || "{}");
      } catch (err) {
        setLocalError(`The JSON is not valid: ${err.message}`);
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

  const message = localError || error;
  const formBody = (
    <div className="app-fields">
      {fields.map((field) => (
        <FieldControl
          key={field.name}
          field={field}
          value={values[field.name]}
          error={fieldErrors[field.name]}
          onChange={(value) => {
            setValues((prev) => ({ ...prev, [field.name]: value }));
            if (fieldErrors[field.name]) setFieldErrors(({ [field.name]: _omit, ...rest }) => rest);
          }}
        />
      ))}
    </div>
  );
  const jsonBody = (
    <TextArea value={json} onChange={(event) => setJson(event.target.value)} spellCheck={false} aria-label="JSON payload" />
  );

  return (
    <Card as="form" id="predict-form" className="app-predict" onSubmit={submit} noValidate
      onKeyDown={(event) => {
        if ((event.metaKey || event.ctrlKey) && event.key === "Enter") submit(event);
      }}
    >
      <CardHeader
        title="Input"
        description={freeForm ? "No contract yet: send any JSON object." : `${fields.length} feature${fields.length === 1 ? "" : "s"} the model expects`}
      />
      <div className="app-predict__body">
        {freeForm ? (
          jsonBody
        ) : (
          <SegmentedTabs
            value={mode}
            onValueChange={changeMode}
            label="Input mode"
            items={[
              { value: "form", label: "Form", icon: ListBulletIcon },
              { value: "json", label: "JSON", icon: CodeIcon },
            ]}
          >
            <TabPanel value="form" className="app-tabpanel">{formBody}</TabPanel>
            <TabPanel value="json" className="app-tabpanel">{jsonBody}</TabPanel>
          </SegmentedTabs>
        )}
        {message && (
          <Callout tone="danger" title="Prediction failed">
            {message}
          </Callout>
        )}
      </div>
      <footer className="app-predict__footer">
        {!freeForm && (
          <div className="app-predict__tools">
            <Button type="button" variant="ghost" size="sm" onClick={() => fill(exampleValues(fields))}>
              <MagicWandIcon />
              Example
            </Button>
            <Button type="button" variant="ghost" size="sm" onClick={() => fill(emptyValues(fields))}>
              <ResetIcon />
              Clear
            </Button>
          </div>
        )}
        <span className="app-predict__shortcut">
          <Kbd>Ctrl</Kbd>
          <Kbd>Enter</Kbd>
        </span>
        <Button type="submit" size="lg" loading={submitting} disabled={!ready} className="app-predict__submit">
          {!submitting && <LightningBoltIcon />}
          {submitting ? "Predicting" : "Predict"}
        </Button>
      </footer>
    </Card>
  );
}
