/** Controls: 40px, every state comes from app.css (hover, active, focus-visible, disabled). */
import { useId } from "react";

export type Option = { value: string; label: string };

export function Seg<T extends string>({
  label,
  options,
  value,
  onChange,
}: {
  label: string;
  options: { value: T; label: string }[];
  value: T;
  onChange: (v: T) => void;
}) {
  return (
    <div className="seg" role="group" aria-label={label}>
      {options.map((o) => (
        <button
          key={o.value}
          type="button"
          aria-pressed={o.value === value}
          onClick={() => onChange(o.value)}
        >
          {o.label}
        </button>
      ))}
    </div>
  );
}

/** A labelled select. `hideLabel` keeps the label for screen readers only. */
export function SelectField({
  label,
  value,
  options,
  onChange,
  hideLabel,
  disabled,
  name,
}: {
  label: string;
  value: string;
  options: Option[];
  onChange: (v: string) => void;
  hideLabel?: boolean;
  disabled?: boolean;
  name?: string;
}) {
  const id = useId();
  return (
    <label className="field" htmlFor={id}>
      <span className={hideLabel ? "visually-hidden" : undefined}>{label}</span>
      <select
        id={id}
        className="select"
        name={name}
        value={value}
        disabled={disabled}
        onChange={(e) => onChange(e.target.value)}
      >
        {options.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
    </label>
  );
}
