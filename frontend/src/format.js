export function format(value) {
  if (value == null) return '—'
  if (typeof value !== 'number' || Number.isInteger(value)) return value
  return Math.abs(value) < 0.001 || Math.abs(value) >= 1e6
    ? value.toExponential(3) : Number(value.toPrecision(6))
}
