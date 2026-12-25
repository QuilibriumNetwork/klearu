// Header chip + popover for copy-on-write incognito sandbox mode.
//
// Off: discreet sunglasses chip; click → inspect details & start sandbox.
// On:  high-contrast purple chip showing elapsed time; popover lets the user
//      reset back to a clean golden clone mid-experiment or exit incognito.

import { useEffect, useState } from 'react';
import {
  incognitoReset,
  incognitoStart,
  incognitoStatus,
  incognitoStop,
  type IncognitoStatus,
} from '../lib/tauri';

const INCOGNITO_SYNC_EVENT = 'klearu:incognito-changed';

export default function IncognitoToggle({ onChanged }: { onChanged?: (s: IncognitoStatus) => void }) {
  const [status, setStatus] = useState<IncognitoStatus | null>(null);
  const [busy, setBusy] = useState(false);
  const [open, setOpen] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    incognitoStatus().then((s) => { setStatus(s); }).catch(() => {});
    const onExternal = (ev: Event) => {
      const detail = (ev as CustomEvent<IncognitoStatus>).detail;
      if (detail && typeof detail.active === 'boolean') {
        setStatus(detail);
        onChanged?.(detail);
      }
    };
    window.addEventListener(INCOGNITO_SYNC_EVENT, onExternal);
    return () => window.removeEventListener(INCOGNITO_SYNC_EVENT, onExternal);
  }, [onChanged]);

  // Live elapsed counter while active.
  const [now, setNow] = useState<number>(Math.floor(Date.now() / 1000));
  useEffect(() => {
    if (!status?.active) return;
    const t = setInterval(() => setNow(Math.floor(Date.now() / 1000)), 1000);
    return () => clearInterval(t);
  }, [status?.active]);

  if (!status) return null;

  function applyStatus(next: IncognitoStatus) {
    setStatus(next);
    onChanged?.(next);
    window.dispatchEvent(new CustomEvent<IncognitoStatus>(INCOGNITO_SYNC_EVENT, { detail: next }));
  }

  async function toggle() {
    if (!status) return;
    setBusy(true); setErr(null);
    try {
      const next = status.active
        ? await incognitoStop()
        : await incognitoStart();
      applyStatus(next);
      setOpen(false);
    } catch (e) {
      const msg = (e && typeof e === 'object' && 'message' in e)
        ? (e as { message: string }).message
        : String(e);
      setErr(msg);
    } finally {
      setBusy(false);
    }
  }

  async function resetToGolden() {
    setBusy(true); setErr(null);
    try {
      const next = await incognitoReset();
      applyStatus(next);
      setOpen(false);
    } catch (e) {
      const msg = (e && typeof e === 'object' && 'message' in e)
        ? (e as { message: string }).message
        : String(e);
      setErr(msg);
    } finally {
      setBusy(false);
    }
  }

  const active = status.active;
  const elapsed = active && status.started_at ? Math.max(0, now - status.started_at) : 0;
  const elapsedLabel = elapsed > 60
    ? `${Math.floor(elapsed / 60)}m${(elapsed % 60).toString().padStart(2, '0')}s`
    : `${elapsed}s`;

  return (
    <div className="relative">
      <button
        onClick={() => setOpen((o) => !o)}
        className={`flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-medium transition-colors ${
          active
            ? 'bg-purple-700 text-purple-50 ring-1 ring-purple-400'
            : 'bg-gray-700 text-gray-400 hover:bg-gray-600'
        }`}
        title={active ? 'Incognito sandbox active — click to reset or exit' : 'Click for copy-on-write incognito sandbox'}
      >
        <span className="text-sm leading-none">🕶</span>
        {active ? (
          <span className="tabular-nums">Incognito · {elapsedLabel}</span>
        ) : (
          <span>Incognito</span>
        )}
      </button>

      {open && (
        <div className="absolute right-0 mt-1 w-96 bg-gray-900 border border-gray-700 rounded-lg shadow-xl p-3 z-50">
          <div className="text-sm font-medium text-gray-100 mb-1">
            {active ? 'Incognito sandbox is active' : 'Start an incognito sandbox'}
          </div>
          <div className="text-[11px] text-purple-300/90 mb-2 leading-snug">
            Starts from a copy-on-write RAM clone of your golden database.
            Experiment freely with chat, memories, steering, and media without modifying disk state.
          </div>
          <div className="text-[11px] text-gray-400 mb-1 mt-1">In-memory only:</div>
          <ul className="text-[11px] text-gray-300 space-y-0.5 mb-3 leading-snug">
            {(status.disabled_features ?? []).map((f, i) => (
              <li key={i} className="flex gap-1.5">
                <span className="text-purple-400">·</span>
                <span>{f}</span>
              </li>
            ))}
          </ul>
          <div className="text-[11px] text-gray-400 mb-1">Refused (would touch disk):</div>
          <ul className="text-[11px] text-gray-300 space-y-0.5 mb-3 leading-snug">
            {(status.blocked_features ?? []).map((f, i) => (
              <li key={i} className="flex gap-1.5">
                <span className="text-red-400">×</span>
                <span>{f}</span>
              </li>
            ))}
          </ul>
          <div className="text-[10px] text-gray-500 mb-3">
            Zero disk writes: every mutation stays in RAM and rolls back cleanly to
            your untouched golden SQLite database on stop or reset.
          </div>
          {err && <div className="text-[11px] text-red-300 mb-2">{err}</div>}
          <div className="flex justify-end gap-2">
            <button
              onClick={() => setOpen(false)}
              className="text-xs px-2 py-1 rounded bg-gray-800 hover:bg-gray-700 text-gray-200"
            >
              Cancel
            </button>
            {active && (
              <button
                onClick={() => { void resetToGolden(); }}
                disabled={busy}
                className="text-xs px-2.5 py-1 rounded bg-amber-700 hover:bg-amber-600 text-amber-50 disabled:opacity-50"
                title="Discard experimental edits and re-clone fresh from golden storage"
              >
                ↺ Reset to Golden
              </button>
            )}
            <button
              onClick={() => { void toggle(); }}
              disabled={busy}
              className={`text-xs px-3 py-1 rounded text-gray-100 disabled:opacity-50 ${
                active
                  ? 'bg-red-800 hover:bg-red-700'
                  : 'bg-purple-700 hover:bg-purple-600'
              }`}
            >
              {busy ? '…' : (active ? 'Exit incognito' : 'Start incognito')}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
