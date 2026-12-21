// Local chat panel — runs against the in-process LLM via Tauri.
// Includes a sidebar with conversation list + an "engine" widget for
// loading the checkpoint, and a transcript / input area.

import { useEffect, useRef, useState } from 'react';
import {
  isTauri,
  llmStatus,
  llmLoad,
  llmUnload,
  settingsGet,
  settingsSet,
  type LlmStatus,
} from '../lib/tauri';
import { useLocalChat } from '../hooks/useLocalChat';
import AssistantBubble from './AssistantBubble';

export default function LocalChatPanel() {
  const chat = useLocalChat();
  const [status, setStatus] = useState<LlmStatus | null>(null);
  const [loadPath, setLoadPath] = useState('');
  const [loadErr, setLoadErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => { llmStatus().then(setStatus).catch(() => {}); }, []);

  async function loadDir(path: string) {
    setLoadErr(null);
    setLoading(true);
    try {
      const s = await llmLoad(path);
      setStatus(s);
      setLoadPath('');
    } catch (e) {
      const msg = (e && typeof e === 'object' && 'message' in e) ? (e as { message: string }).message : String(e);
      setLoadErr(msg);
    } finally { setLoading(false); }
  }

  async function pickAndLoad() {
    let path = loadPath.trim();
    if (!path) {
      try {
        const { open } = await import('@tauri-apps/plugin-dialog');
        const picked = await open({ directory: true, multiple: false, title: 'Select model directory' });
        if (typeof picked === 'string') path = picked;
        else return;
      } catch (e) { setLoadErr(String(e)); return; }
    }
    await loadDir(path);
  }

  async function reloadCurrent() {
    if (!status?.model_dir) return;
    await loadDir(status.model_dir);
  }

  async function unload() {
    await llmUnload();
    setStatus(await llmStatus());
  }

  return (
    <div className="flex flex-1 min-h-0">
      {/* Sidebar: engine + conversations */}
      <aside className="w-72 flex flex-col border-r border-gray-700 bg-gray-900">
        <EnginePanel
          status={status}
          loadPath={loadPath}
          setLoadPath={setLoadPath}
          onLoad={pickAndLoad}
          onReload={reloadCurrent}
          onUnload={unload}
          loading={loading}
          err={loadErr}
        />
        <div className="flex items-center justify-between px-3 py-2 border-t border-b border-gray-700 text-xs text-gray-400">
          <span>Conversations</span>
          <button
            onClick={() => chat.newConversation()}
            className="text-gray-300 hover:text-white px-1 rounded hover:bg-gray-800"
            title="New conversation"
          >
            +
          </button>
        </div>
        <div className="flex-1 overflow-y-auto">
          {chat.conversations.length === 0 && (
            <div className="px-3 py-4 text-xs text-gray-500">No conversations yet.</div>
          )}
          {chat.conversations.map((c) => (
            <button
              key={c.id}
              onClick={() => chat.selectConversation(c.id)}
              className={`w-full text-left px-3 py-2 border-b border-gray-800 transition-colors text-sm ${
                chat.conversation?.id === c.id ? 'bg-gray-800 text-gray-100' : 'text-gray-300 hover:bg-gray-800/50'
              }`}
            >
              <div className="truncate">{c.title || '(untitled)'}</div>
              <div className="text-[10px] text-gray-500">{new Date(c.updated_at * 1000).toLocaleString()}</div>
            </button>
          ))}
        </div>
      </aside>

      {/* Transcript */}
      <section className="flex-1 flex flex-col min-w-0">
        <Transcript chat={chat} engineReady={status?.loaded ?? false} />
        <Composer chat={chat} engineReady={status?.loaded ?? false} />
      </section>
    </div>
  );
}

interface LlmAccelSettings {
  quantMode: string;
  quantAll: boolean;
  wyRank: string;
  bilinearPath: string;
  tropicalKv: boolean;
  tropicalTopk: string;
  gpuBackend: string;
}

const DEFAULT_LLM_ACCEL: LlmAccelSettings = {
  quantMode: 'none',
  quantAll: false,
  wyRank: '0',
  bilinearPath: '',
  tropicalKv: false,
  tropicalTopk: '',
  gpuBackend: 'auto',
};

type LlmStatusWithDevice = LlmStatus & { device_label?: string | null };

function EnginePanel({ status, loadPath, setLoadPath, onLoad, onReload, onUnload, loading, err }: {
  status: LlmStatus | null;
  loadPath: string;
  setLoadPath: (s: string) => void;
  onLoad: () => Promise<void>;
  onReload: () => Promise<void>;
  onUnload: () => Promise<void>;
  loading: boolean;
  err: string | null;
}) {
  const loaded = !!status?.loaded;
  const native = isTauri();
  const [showAccel, setShowAccel] = useState(false);
  const [accel, setAccel] = useState<LlmAccelSettings>(DEFAULT_LLM_ACCEL);
  const [dirtyWhileLoaded, setDirtyWhileLoaded] = useState(false);

  useEffect(() => {
    (async () => {
      try {
        const [qm, qa, wy, bl, tkv, tpk, gb] = await Promise.all([
          settingsGet('llm.quant_mode'),
          settingsGet('llm.quant_all'),
          settingsGet('llm.wy_rank'),
          settingsGet('llm.bilinear_path'),
          settingsGet('llm.tropical_kv'),
          settingsGet('llm.tropical_topk'),
          settingsGet('llm.gpu_backend'),
        ]);
        setAccel({
          quantMode: qm && qm.trim() ? qm.trim() : 'none',
          quantAll: qa === 'true' || qa === '1',
          wyRank: wy && wy.trim() ? wy.trim() : '0',
          bilinearPath: bl ?? '',
          tropicalKv: tkv === 'true' || tkv === '1',
          tropicalTopk: tpk && tpk !== '0' ? tpk : '',
          gpuBackend: gb && gb.trim() ? gb.trim() : 'auto',
        });
      } catch {}
    })();
  }, []);

  // Clear reload prompt whenever a model loads/reloads/unloads.
  useEffect(() => {
    setDirtyWhileLoaded(false);
  }, [status]);

  async function saveSetting(key: string, value: string, patch: Partial<LlmAccelSettings>) {
    setAccel((prev) => ({ ...prev, ...patch }));
    if (loaded) setDirtyWhileLoaded(true);
    try {
      await settingsSet(key, value);
    } catch {}
  }

  async function pickBilinear() {
    if (!native) return;
    try {
      const { open } = await import('@tauri-apps/plugin-dialog');
      const picked = await open({ directory: false, multiple: false, title: 'Select .kbl1 Bilinear MLP checkpoint' });
      if (typeof picked === 'string') {
        await saveSetting('llm.bilinear_path', picked, { bilinearPath: picked });
      }
    } catch {}
  }

  const hasConfiguredAccel =
    accel.quantMode !== 'none'
    || accel.wyRank !== '0'
    || accel.bilinearPath.trim().length > 0
    || accel.tropicalKv
    || accel.gpuBackend !== 'auto';

  const wyRank = status?.wy_rank ?? 0;
  const bilinearLayers = status?.bilinear_layers ?? 0;
  const quantLabel = status?.quant_label ?? null;
  const deviceLabel = (status as LlmStatusWithDevice | null)?.device_label ?? null;
  const showSeparateWyChip = wyRank > 0 && !(quantLabel && quantLabel.includes('WY'));

  return (
    <div className="px-3 py-3 border-b border-gray-700">
      <div className="flex items-center gap-2 text-xs mb-2">
        <span className={`inline-block w-2 h-2 rounded-full ${loaded ? 'bg-emerald-400' : 'bg-gray-500'}`} />
        <span className="text-gray-200 font-medium">LLM engine</span>
        {loaded && (
          <button onClick={onUnload} className="ml-auto text-gray-400 hover:text-gray-200 text-[10px] px-1.5 py-0.5 rounded hover:bg-gray-800">
            unload
          </button>
        )}
      </div>
      {loaded ? (
        <div className="space-y-1.5">
          <div className="text-[11px] text-gray-400 leading-snug truncate" title={status!.model_dir ?? ''}>
            {status!.model_dir}
            <br />
            <span className="text-gray-500">hidden={status!.hidden_size}, layers={status!.num_layers}</span>
          </div>
          {(deviceLabel || quantLabel || showSeparateWyChip || status!.tropical_kv || bilinearLayers > 0) && (
            <div className="flex flex-wrap gap-1">
              {deviceLabel && (
                <span
                  className={`text-[10px] px-1.5 py-0.5 rounded border ${
                    deviceLabel === 'CPU'
                      ? 'border-gray-700 bg-gray-800 text-gray-300'
                      : 'border-sky-800 bg-sky-950/50 text-sky-200'
                  }`}
                >
                  {deviceLabel}
                </span>
              )}
              {quantLabel && (
                <span className="text-[10px] px-1.5 py-0.5 rounded border border-emerald-800 bg-emerald-950/50 text-emerald-200">
                  {quantLabel}
                </span>
              )}
              {showSeparateWyChip && (
                <span className="text-[10px] px-1.5 py-0.5 rounded border border-indigo-800 bg-indigo-950/50 text-indigo-200">
                  WY-{wyRank}
                </span>
              )}
              {status!.tropical_kv && (
                <span className="text-[10px] px-1.5 py-0.5 rounded border border-amber-800 bg-amber-950/50 text-amber-200">
                  Tropical KV
                </span>
              )}
              {bilinearLayers > 0 && (
                <span className="text-[10px] px-1.5 py-0.5 rounded border border-purple-800 bg-purple-950/50 text-purple-200">
                  Bilinear ({bilinearLayers}L)
                </span>
              )}
            </div>
          )}
          {err && <div className="text-[11px] text-red-300">{err}</div>}
        </div>
      ) : (
        <>
          <input
            placeholder="model dir (or pick…)"
            value={loadPath}
            onChange={(e) => setLoadPath(e.target.value)}
            className="w-full bg-gray-800 border border-gray-700 rounded px-2 py-1 text-xs text-gray-100 mb-1"
          />
          <button
            onClick={onLoad}
            disabled={loading}
            className="w-full text-xs bg-blue-700 hover:bg-blue-600 disabled:bg-gray-800 disabled:text-gray-500 text-gray-100 rounded py-1"
          >
            {loading ? 'loading…' : 'Load checkpoint'}
          </button>
          {err && <div className="mt-2 text-[11px] text-red-300">{err}</div>}
        </>
      )}

      {/* Collapsible Quantization & exotic LA drawer */}
      <div className="mt-2 pt-2 border-t border-gray-800">
        <button
          type="button"
          onClick={() => setShowAccel((v) => !v)}
          className="w-full flex items-center gap-1 text-[11px] text-gray-400 hover:text-gray-200"
        >
          <span>{showAccel ? '▾' : '▸'}</span>
          <span>⚙ Quantization &amp; exotic LA</span>
          {hasConfiguredAccel && (
            <span className="ml-auto inline-block w-1.5 h-1.5 rounded-full bg-emerald-400" title="Custom acceleration configured" />
          )}
        </button>

        {showAccel && (
          <div className="mt-2 space-y-2 text-[11px]">
            <div className="space-y-0.5">
              <label className="text-[10px] uppercase tracking-wide text-gray-500 block">
                GPU backend
              </label>
              <select
                value={accel.gpuBackend}
                onChange={(e) => saveSetting('llm.gpu_backend', e.target.value, { gpuBackend: e.target.value })}
                className="w-full bg-gray-800 border border-gray-700 rounded px-2 py-1 text-xs text-gray-100"
              >
                <option value="auto">Auto</option>
                <option value="cpu">CPU</option>
                <option value="cuda">CUDA (NVIDIA)</option>
                <option value="hip">HIP (AMD ROCm)</option>
              </select>
            </div>

            <div className="space-y-0.5">
              <label className="text-[10px] uppercase tracking-wide text-gray-500 block">
                Weight quantization
              </label>
              <select
                value={accel.quantMode}
                onChange={(e) => saveSetting('llm.quant_mode', e.target.value, { quantMode: e.target.value })}
                className="w-full bg-gray-800 border border-gray-700 rounded px-2 py-1 text-xs text-gray-100"
              >
                <option value="none">None (BF16)</option>
                <option value="leech_2_5">Leech Λ24 2.5-bit (2.67 bpw)</option>
                <option value="leech_1_5">Leech Λ24 1.5-bit (1.67 bpw)</option>
                <option value="e8_3">E8 3-bit (3.25 bpw)</option>
                <option value="e8_2">E8 2-bit (2.25 bpw)</option>
              </select>
            </div>

            <label className="flex items-center gap-1.5 text-gray-300 cursor-pointer">
              <input
                type="checkbox"
                checked={accel.quantAll}
                onChange={(e) => saveSetting('llm.quant_all', e.target.checked ? 'true' : 'false', { quantAll: e.target.checked })}
                className="rounded border-gray-700 bg-gray-800"
              />
              <span>Quantize all projections <span className="text-gray-500">(off = MLP only)</span></span>
            </label>

            <div className="flex items-center gap-2">
              <label className="text-gray-400 shrink-0">Compact WY rank</label>
              <select
                value={accel.wyRank}
                onChange={(e) => saveSetting('llm.wy_rank', e.target.value, { wyRank: e.target.value })}
                className="ml-auto w-20 bg-gray-800 border border-gray-700 rounded px-2 py-0.5 text-xs text-gray-100"
              >
                <option value="0">Off</option>
                <option value="8">8</option>
                <option value="16">16</option>
                <option value="32">32</option>
              </select>
            </div>

            <div className="space-y-0.5">
              <label className="text-[10px] uppercase tracking-wide text-gray-500 block">
                Bilinear MLP (.kbl1)
              </label>
              <div className="flex items-center gap-1">
                <input
                  value={accel.bilinearPath}
                  placeholder="optional path to .kbl1"
                  onChange={(e) => setAccel((prev) => ({ ...prev, bilinearPath: e.target.value }))}
                  onBlur={() => saveSetting('llm.bilinear_path', accel.bilinearPath.trim(), { bilinearPath: accel.bilinearPath.trim() })}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      e.preventDefault();
                      saveSetting('llm.bilinear_path', accel.bilinearPath.trim(), { bilinearPath: accel.bilinearPath.trim() });
                    }
                  }}
                  className="flex-1 min-w-0 bg-gray-800 border border-gray-700 rounded px-2 py-0.5 text-xs text-gray-100"
                />
                {native && (
                  <button
                    type="button"
                    onClick={pickBilinear}
                    className="text-[10px] px-1.5 py-1 rounded bg-gray-700 hover:bg-gray-600 text-gray-100 shrink-0"
                  >
                    …
                  </button>
                )}
              </div>
            </div>

            <div className="space-y-1 pt-0.5">
              <label className="flex items-center gap-1.5 text-gray-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={accel.tropicalKv}
                  onChange={(e) => saveSetting('llm.tropical_kv', e.target.checked ? 'true' : 'false', { tropicalKv: e.target.checked })}
                  className="rounded border-gray-700 bg-gray-800"
                />
                <span>Tropical (max, +) KV pruning</span>
              </label>
              {accel.tropicalKv && (
                <div className="flex items-center gap-2 pl-5">
                  <label className="text-gray-400 shrink-0">Top-K</label>
                  <input
                    type="number"
                    min={0}
                    placeholder="auto"
                    value={accel.tropicalTopk}
                    onChange={(e) => setAccel((prev) => ({ ...prev, tropicalTopk: e.target.value }))}
                    onBlur={() => saveSetting('llm.tropical_topk', accel.tropicalTopk.trim() || '0', { tropicalTopk: accel.tropicalTopk.trim() })}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') {
                        e.preventDefault();
                        saveSetting('llm.tropical_topk', accel.tropicalTopk.trim() || '0', { tropicalTopk: accel.tropicalTopk.trim() });
                      }
                    }}
                    className="ml-auto w-20 bg-gray-800 border border-gray-700 rounded px-2 py-0.5 text-xs text-gray-100"
                  />
                </div>
              )}
            </div>

            {loaded && dirtyWhileLoaded && (
              <div className="flex items-center gap-2 text-[10px] text-amber-300 bg-amber-950/40 border border-amber-800/70 rounded px-2 py-1">
                <span>Reload checkpoint to apply changes</span>
                {status?.model_dir && (
                  <button
                    type="button"
                    disabled={loading}
                    onClick={onReload}
                    className="ml-auto px-1.5 py-0.5 rounded bg-amber-800/70 hover:bg-amber-700 text-amber-50 disabled:opacity-50"
                  >
                    {loading ? '…' : 'Reload'}
                  </button>
                )}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

function Transcript({ chat, engineReady }: { chat: ReturnType<typeof useLocalChat>; engineReady: boolean; }) {
  const scrollRef = useRef<HTMLDivElement | null>(null);
  useEffect(() => {
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [chat.messages.length, chat.streamingText]);

  return (
    <div ref={scrollRef} className="flex-1 overflow-y-auto px-4 py-4 space-y-3">
      {!engineReady && chat.messages.length === 0 && (
        <div className="text-sm text-gray-500 italic">
          Load a checkpoint in the sidebar to start chatting.
        </div>
      )}
      {chat.messages.map((m, i) => (
        <div key={m.id ?? i} className={m.role === 'user' ? 'flex justify-end' : 'flex justify-start'}>
          {m.role === 'user' ? (
            <div className="max-w-[80%] rounded-lg px-3 py-2 text-sm whitespace-pre-wrap bg-blue-900/40 text-blue-100">
              {m.content}
            </div>
          ) : (
            <AssistantBubble text={m.content} messageId={m.id} />
          )}
        </div>
      ))}
      {(chat.streamingText || chat.generating) && (
        <div className="flex flex-col items-start gap-1">
          {chat.streamingText && <AssistantBubble text={chat.streamingText} streaming />}
          {chat.pendingTools.length > 0 && (
            <div className="flex flex-wrap gap-1 px-2">
              {chat.pendingTools.map((t, i) => (
                <span
                  key={`${t.iter}-${t.name}-${i}`}
                  className="text-[10px] px-2 py-0.5 rounded-full bg-amber-900/40 text-amber-200 animate-pulse"
                >
                  ⚙ running {t.name}…
                </span>
              ))}
            </div>
          )}
        </div>
      )}
      {chat.error && (
        <div className="text-xs text-red-300 bg-red-900/30 rounded px-2 py-1">{chat.error}</div>
      )}
    </div>
  );
}

function Composer({ chat, engineReady }: { chat: ReturnType<typeof useLocalChat>; engineReady: boolean; }) {
  const [text, setText] = useState('');
  async function submit() {
    if (!text.trim() || chat.generating) return;
    const t = text;
    setText('');
    await chat.send(t);
  }
  return (
    <div className="border-t border-gray-700 px-3 py-2 flex items-end gap-2">
      <textarea
        value={text}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); submit(); }
        }}
        disabled={!engineReady}
        placeholder={engineReady ? 'Message — Enter to send, Shift-Enter for newline' : 'Load a checkpoint first…'}
        className="flex-1 bg-gray-800 border border-gray-700 rounded px-3 py-2 text-sm text-gray-100 disabled:opacity-60 resize-none min-h-[40px] max-h-40"
        rows={1}
      />
      {chat.generating ? (
        <button onClick={chat.abort} className="text-sm px-3 py-2 rounded bg-amber-700 hover:bg-amber-600 text-amber-50">
          Stop
        </button>
      ) : (
        <button onClick={submit} disabled={!engineReady || !text.trim()} className="text-sm px-3 py-2 rounded bg-blue-700 hover:bg-blue-600 disabled:bg-gray-800 disabled:text-gray-500 text-gray-100">
          Send
        </button>
      )}
    </div>
  );
}
