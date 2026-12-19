import { Dialog } from "radix-ui";
import { Pencil, X } from "lucide-react";
import { useState } from "react";
import type { Correction, Ingredient } from "../api/types";

const units = {
  g: "Grams",
  kg: "Kilograms",
  ml: "Millilitres",
  l: "Litres",
  tsp: "Teaspoons",
  tbsp: "Tablespoons",
  cup: "Cups",
  pinch: "Pinches",
  bowl: "Bowls",
  glass: "Glasses",
  handful: "Handfuls",
  piece: "Pieces",
};
type Props = {
  original: Ingredient;
  index: number;
  display: string;
  servings: number;
  edit?: Correction;
  save: (value?: Correction) => Promise<void>;
};
export function AmountEditor({
  original,
  index,
  display,
  servings,
  edit,
  save,
}: Props) {
  const [open, setOpen] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [unit, setUnit] = useState("");
  const unknown = original.quantity_source === "unknown";
  const spoon = original.spoon_count;
  const ml = unknown ? original.suggested_ml : null;
  async function submit(value?: Correction) {
    setError("");
    setBusy(true);
    try {
      await save(value);
      setOpen(false);
    } catch (e) {
      setError(
        e instanceof Error ? e.message : "Could not save. Please retry.",
      );
    } finally {
      setBusy(false);
    }
  }
  const needsInput = unknown && !edit;
  return (
    <Dialog.Root
      open={open}
      onOpenChange={(v) => {
        if (busy) return;
        setUnit(
          edit?.unit ?? (ml ? "ml" : unknown ? "" : (original.unit ?? "")),
        );
        setError("");
        setOpen(v);
      }}
    >
      <Dialog.Trigger
        className={
          "amount-link mono ml-auto" + (needsInput ? " unresolved" : "")
        }
        aria-label={
          needsInput
            ? "Confirm amount for " +
              original.name +
              (ml ? ", possibly " + ml + " ml" : "")
            : "Edit amount for " + original.name + ", " + display
        }
      >
        {needsInput && ml ? "Confirm " + ml + " ml?" : display}
        <Pencil size={14} />
      </Dialog.Trigger>
      <Dialog.Portal>
        <Dialog.Overlay className="veil" />
        <Dialog.Content className="paper amount-editor">
          <div className="flex items-center justify-between">
            <Dialog.Title>{original.name}</Dialog.Title>
            <Dialog.Close aria-label="Close editor" disabled={busy}>
              <X />
            </Dialog.Close>
          </div>
          <Dialog.Description>
            Enter the amount for the original {servings}{" "}
            {servings === 1 ? "serving" : "servings"}. Your changes apply to
            this browser only.
          </Dialog.Description>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              const data = new FormData(e.currentTarget);
              const quantity = Number(data.get("quantity"));
              const maximum = data.get("maximum")
                ? Number(data.get("maximum"))
                : undefined;
              if (maximum !== undefined && maximum <= quantity) {
                setError("The upper amount must be larger than the first.");
                return;
              }
              void submit({ index, quantity, maximum, unit });
            }}
          >
            {ml && !edit && (
              <p className="sample-note">
                Did the cook mean {ml} ml? The unit was unclear in the audio.
                Check the recording before saving.
              </p>
            )}
            {spoon && (
              <fieldset>
                <legend>
                  The cook said {spoon}
                  {original.spoon_max ? "–" + original.spoon_max : ""} spoons.
                  Which size?
                </legend>
                {["tsp", "tbsp"].map((u) => (
                  <button
                    type="button"
                    key={u}
                    className="outline"
                    aria-pressed={unit === u}
                    onClick={() => setUnit(u)}
                  >
                    {u === "tsp" ? "Teaspoon" : "Tablespoon"}
                  </button>
                ))}
              </fieldset>
            )}
            <div className="amount-fields">
              <label>
                Amount
                <input
                  required
                  type="number"
                  inputMode="decimal"
                  name="quantity"
                  min="0.01"
                  max="100000"
                  step="0.01"
                  defaultValue={
                    edit?.quantity ??
                    ml ??
                    spoon ??
                    (unknown
                      ? undefined
                      : (original.estimated_quantity ?? undefined))
                  }
                />
              </label>
              <label>
                Up to (optional)
                <input
                  type="number"
                  inputMode="decimal"
                  name="maximum"
                  min="0.01"
                  max="100000"
                  step="0.01"
                  defaultValue={
                    edit
                      ? edit.maximum
                      : (original.spoon_max ??
                        (unknown
                          ? undefined
                          : (original.quantity_max ?? undefined)))
                  }
                />
              </label>
            </div>
            <label>
              Unit
              <select
                required
                value={unit}
                onChange={(e) => setUnit(e.target.value)}
              >
                <option value="">Choose unit</option>
                {Object.entries(units).map(([u, name]) => (
                  <option key={u} value={u}>
                    {name} ({u})
                  </option>
                ))}
              </select>
            </label>
            {error && (
              <p className="alert" role="alert">
                {error}
              </p>
            )}
            <div className="flex items-center justify-between gap-2 flex-wrap">
              {edit && (
                <button
                  type="button"
                  className="outline"
                  disabled={busy}
                  onClick={() => void submit()}
                >
                  Reset amount
                </button>
              )}
              <button className="primary ml-auto" disabled={busy}>
                {busy ? "Saving…" : "Save amount"}
              </button>
            </div>
          </form>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}
