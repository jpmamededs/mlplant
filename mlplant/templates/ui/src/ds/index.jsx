/* Sprout design system — React components built on Radix Primitives.
   Styling lives in ds.css and only uses semantic --sp-* tokens. */
import { createContext, forwardRef, useCallback, useContext, useState } from "react";
import {
  Collapsible as CollapsiblePrimitive,
  Label as LabelPrimitive,
  Popover as PopoverPrimitive,
  Progress as ProgressPrimitive,
  ScrollArea as ScrollAreaPrimitive,
  Select as SelectPrimitive,
  Separator as SeparatorPrimitive,
  Slot,
  Switch as SwitchPrimitive,
  Tabs as TabsPrimitive,
  Toast as ToastPrimitive,
  Tooltip as TooltipPrimitive,
} from "radix-ui";
import {
  CheckCircledIcon,
  CheckIcon,
  ChevronDownIcon,
  Cross2Icon,
  CrossCircledIcon,
  ExclamationTriangleIcon,
  InfoCircledIcon,
} from "@radix-ui/react-icons";

const cx = (...parts) => parts.filter(Boolean).join(" ");

/* Actions -------------------------------------------------------------- */

export const Button = forwardRef(function Button(
  { variant = "solid", size = "md", loading = false, asChild = false, className, children, disabled, ...props },
  ref,
) {
  const classes = cx("sp-button", `sp-button--${variant}`, `sp-button--${size}`, className);
  if (asChild) {
    // Slot requires exactly one child element (e.g. an <a>), so no spinner/wrapper here.
    return (
      <Slot.Root ref={ref} className={classes} {...props}>
        {children}
      </Slot.Root>
    );
  }
  return (
    <button ref={ref} className={classes} data-loading={loading || undefined} disabled={disabled || loading} {...props}>
      {loading && <Spinner />}
      <span className="sp-button__label">{children}</span>
    </button>
  );
});

export const IconButton = forwardRef(function IconButton({ label, variant = "ghost", className, children, ...props }, ref) {
  return (
    <Tooltip content={label}>
      <button ref={ref} type="button" aria-label={label} className={cx("sp-icon-button", `sp-button--${variant}`, className)} {...props}>
        {children}
      </button>
    </Tooltip>
  );
});

export function Spinner({ size = 14 }) {
  return <span className="sp-spinner" style={{ width: size, height: size }} aria-hidden="true" />;
}

/* Layout & display ----------------------------------------------------- */

export function Card({ as: Comp = "section", className, children, ...props }) {
  return (
    <Comp className={cx("sp-card", className)} {...props}>
      {children}
    </Comp>
  );
}

export function CardHeader({ title, description, actions }) {
  return (
    <header className="sp-card__header">
      <div className="sp-card__heading">
        <h2 className="sp-card__title">{title}</h2>
        {description && <p className="sp-card__description">{description}</p>}
      </div>
      {actions && <div className="sp-card__actions">{actions}</div>}
    </header>
  );
}

export function Badge({ tone = "neutral", children, className }) {
  return <span className={cx("sp-badge", `sp-badge--${tone}`, className)}>{children}</span>;
}

export function Kbd({ children }) {
  return <kbd className="sp-kbd">{children}</kbd>;
}

export function Separator(props) {
  return <SeparatorPrimitive.Root className="sp-separator" {...props} />;
}

export function Skeleton({ height = 16, className }) {
  return <div className={cx("sp-skeleton", className)} style={{ height }} aria-hidden="true" />;
}

const CALLOUT_ICON = { danger: CrossCircledIcon, warning: ExclamationTriangleIcon, info: InfoCircledIcon, success: CheckCircledIcon };

export function Callout({ tone = "info", title, children }) {
  const Icon = CALLOUT_ICON[tone];
  return (
    <div className={cx("sp-callout", `sp-callout--${tone}`)} role={tone === "danger" ? "alert" : "status"}>
      <Icon className="sp-callout__icon" />
      <div className="sp-callout__body">
        {title && <p className="sp-callout__title">{title}</p>}
        <div className="sp-callout__text">{children}</div>
      </div>
    </div>
  );
}

/* Forms ---------------------------------------------------------------- */

export function Field({ id, label, required, meta, hint, error, children }) {
  return (
    <div className="sp-field" data-invalid={error ? "" : undefined}>
      <div className="sp-field__top">
        <LabelPrimitive.Root htmlFor={id} className="sp-field__label" title={typeof label === "string" ? label : undefined}>
          {label}
          {required && <span className="sp-field__required" aria-hidden="true">*</span>}
        </LabelPrimitive.Root>
        {meta && <span className="sp-field__meta">{meta}</span>}
      </div>
      {children}
      {error ? (
        <p id={`${id}-message`} className="sp-field__error">{error}</p>
      ) : hint ? (
        <p id={`${id}-message`} className="sp-field__hint">{hint}</p>
      ) : null}
    </div>
  );
}

export const TextField = forwardRef(function TextField({ invalid, mono, className, ...props }, ref) {
  return (
    <input
      ref={ref}
      className={cx("sp-input", mono && "sp-input--mono", className)}
      aria-invalid={invalid || undefined}
      {...props}
    />
  );
});

export const TextArea = forwardRef(function TextArea({ className, ...props }, ref) {
  return <textarea ref={ref} className={cx("sp-input", "sp-textarea", className)} {...props} />;
});

export function Select({ id, value, onValueChange, options, placeholder = "Select…", invalid, allowEmpty }) {
  const EMPTY = "__sp_empty__";
  return (
    <SelectPrimitive.Root value={value === "" || value == null ? undefined : String(value)} onValueChange={(v) => onValueChange(v === EMPTY ? "" : v)}>
      <SelectPrimitive.Trigger id={id} className="sp-input sp-select__trigger" aria-invalid={invalid || undefined}>
        <SelectPrimitive.Value placeholder={placeholder} />
        <SelectPrimitive.Icon className="sp-select__chevron">
          <ChevronDownIcon />
        </SelectPrimitive.Icon>
      </SelectPrimitive.Trigger>
      <SelectPrimitive.Portal>
        <SelectPrimitive.Content className="sp-popover sp-select__content" position="popper" sideOffset={6}>
          <SelectPrimitive.Viewport className="sp-select__viewport">
            {allowEmpty && (
              <SelectPrimitive.Item value={EMPTY} className="sp-select__item sp-select__item--empty">
                <SelectPrimitive.ItemText>None</SelectPrimitive.ItemText>
              </SelectPrimitive.Item>
            )}
            {options.map((option) => (
              <SelectPrimitive.Item key={String(option)} value={String(option)} className="sp-select__item">
                <SelectPrimitive.ItemText>{String(option)}</SelectPrimitive.ItemText>
                <SelectPrimitive.ItemIndicator className="sp-select__check">
                  <CheckIcon />
                </SelectPrimitive.ItemIndicator>
              </SelectPrimitive.Item>
            ))}
          </SelectPrimitive.Viewport>
        </SelectPrimitive.Content>
      </SelectPrimitive.Portal>
    </SelectPrimitive.Root>
  );
}

export function Switch({ id, checked, onCheckedChange, label }) {
  return (
    <div className="sp-switch-row">
      <SwitchPrimitive.Root id={id} checked={checked} onCheckedChange={onCheckedChange} className="sp-switch">
        <SwitchPrimitive.Thumb className="sp-switch__thumb" />
      </SwitchPrimitive.Root>
      {label && <span className="sp-switch__label">{label}</span>}
    </div>
  );
}

/* Navigation ----------------------------------------------------------- */

export function SegmentedTabs({ value, onValueChange, items, label, children }) {
  return (
    <TabsPrimitive.Root value={value} onValueChange={onValueChange} className="sp-tabs">
      <TabsPrimitive.List className="sp-tabs__list" aria-label={label}>
        {items.map(({ value: v, label: text, icon: Icon }) => (
          <TabsPrimitive.Trigger key={v} value={v} className="sp-tabs__trigger">
            {Icon && <Icon />}
            {text}
          </TabsPrimitive.Trigger>
        ))}
      </TabsPrimitive.List>
      {children}
    </TabsPrimitive.Root>
  );
}

export const TabPanel = TabsPrimitive.Content;

/* Overlays ------------------------------------------------------------- */

export function TooltipProvider({ children }) {
  return <TooltipPrimitive.Provider delayDuration={300}>{children}</TooltipPrimitive.Provider>;
}

export function Tooltip({ content, children }) {
  if (!content) return children;
  return (
    <TooltipPrimitive.Root>
      <TooltipPrimitive.Trigger asChild>{children}</TooltipPrimitive.Trigger>
      <TooltipPrimitive.Portal>
        <TooltipPrimitive.Content className="sp-tooltip" sideOffset={6}>
          {content}
          <TooltipPrimitive.Arrow className="sp-tooltip__arrow" />
        </TooltipPrimitive.Content>
      </TooltipPrimitive.Portal>
    </TooltipPrimitive.Root>
  );
}

export function Popover({ trigger, children, align = "end", open, onOpenChange }) {
  return (
    <PopoverPrimitive.Root open={open} onOpenChange={onOpenChange}>
      <PopoverPrimitive.Trigger asChild>{trigger}</PopoverPrimitive.Trigger>
      <PopoverPrimitive.Portal>
        <PopoverPrimitive.Content className="sp-popover sp-popover--panel" align={align} sideOffset={8}>
          {children}
          <PopoverPrimitive.Close className="sp-popover__close" aria-label="Close">
            <Cross2Icon />
          </PopoverPrimitive.Close>
        </PopoverPrimitive.Content>
      </PopoverPrimitive.Portal>
    </PopoverPrimitive.Root>
  );
}

const ToastContext = createContext(() => {});

export function ToastProvider({ children }) {
  const [toasts, setToasts] = useState([]);
  const push = useCallback((message, tone = "success") => {
    setToasts((current) => [...current, { id: Date.now() + Math.random(), message, tone }]);
  }, []);
  return (
    <ToastContext.Provider value={push}>
      <ToastPrimitive.Provider swipeDirection="right" duration={2200}>
        {children}
        {toasts.map((toast) => (
          <ToastPrimitive.Root
            key={toast.id}
            className={cx("sp-toast", `sp-toast--${toast.tone}`)}
            onOpenChange={(open) => !open && setToasts((current) => current.filter((t) => t.id !== toast.id))}
          >
            {toast.tone === "danger" ? <CrossCircledIcon /> : <CheckCircledIcon />}
            <ToastPrimitive.Title className="sp-toast__title">{toast.message}</ToastPrimitive.Title>
          </ToastPrimitive.Root>
        ))}
        <ToastPrimitive.Viewport className="sp-toast-viewport" />
      </ToastPrimitive.Provider>
    </ToastContext.Provider>
  );
}

export const useToast = () => useContext(ToastContext);

/* Data display --------------------------------------------------------- */

export function CodeBlock({ children, maxHeight = 260 }) {
  return (
    <ScrollAreaPrimitive.Root className="sp-code" type="auto">
      <ScrollAreaPrimitive.Viewport className="sp-code__viewport" style={{ maxHeight }}>
        <pre className="sp-code__pre">{children}</pre>
      </ScrollAreaPrimitive.Viewport>
      <ScrollAreaPrimitive.Scrollbar orientation="vertical" className="sp-scrollbar">
        <ScrollAreaPrimitive.Thumb className="sp-scrollbar__thumb" />
      </ScrollAreaPrimitive.Scrollbar>
      <ScrollAreaPrimitive.Scrollbar orientation="horizontal" className="sp-scrollbar">
        <ScrollAreaPrimitive.Thumb className="sp-scrollbar__thumb" />
      </ScrollAreaPrimitive.Scrollbar>
      <ScrollAreaPrimitive.Corner />
    </ScrollAreaPrimitive.Root>
  );
}

export function Meter({ value, label, emphasis }) {
  const percent = Math.max(0, Math.min(100, value * 100));
  return (
    <ProgressPrimitive.Root className={cx("sp-meter", emphasis && "sp-meter--emphasis")} value={percent} aria-label={label}>
      <ProgressPrimitive.Indicator className="sp-meter__bar" style={{ transform: `translateX(-${100 - Math.max(percent, 1.5)}%)` }} />
    </ProgressPrimitive.Root>
  );
}

export function Disclosure({ summary, openSummary, children }) {
  const [open, setOpen] = useState(false);
  return (
    <CollapsiblePrimitive.Root open={open} onOpenChange={setOpen} className="sp-disclosure">
      <CollapsiblePrimitive.Trigger className="sp-disclosure__trigger">
        <ChevronDownIcon className="sp-disclosure__chevron" />
        {open ? openSummary || summary : summary}
      </CollapsiblePrimitive.Trigger>
      <CollapsiblePrimitive.Content className="sp-disclosure__content">{children}</CollapsiblePrimitive.Content>
    </CollapsiblePrimitive.Root>
  );
}
