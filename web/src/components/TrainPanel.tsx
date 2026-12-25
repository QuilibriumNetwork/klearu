// Train + datasets panel.
//
// Sub-views, switched via a small tab bar at the top:
//   - Jobs: list of recent training/distillation runs with live progress
//   - Flow: launch `flow_train` (Rectified Flow / System M MeanFlow / System V Port-Hamiltonian)
//   - JEPA: launch `jepa_train` (JEPA World Model Systems A–D + N, T, U, V)
//   - AR Image: launch an `img_train` run
//   - Distill: launch the SDXL → DaViT → VAE-tokens distillation script
//   - Datasets: register existing directories / manifests as datasets

import { useCallback, useEffect, useState } from 'react';
import {
  datasetDelete,
  datasetList,
  datasetUpsert,
  isTauri,
  jobAbort,
  jobDistill,
  jobGet,
  jobList,
  jobLogTail,
  jobTrainFlow,
  jobTrainImage,
  jobTrainJepa,
  type DatasetKind,
  type DatasetRow,
  type JobDistillArgs,
  type JobProgress,
  type JobRow,
  type JobTrainFlowArgs,
  type JobTrainImageArgs,
  type JobTrainJepaArgs,
} from '../lib/tauri';

type Sub = 'jobs' | 'flow' | 'jepa' | 'train' | 'distill' | 'datasets';

const SUB_TABS: { id: Sub; label: string }[] = [
  { id: 'jobs', label: 'Jobs' },
  { id: 'flow', label: 'Flow' },
  { id: 'jepa', label: 'JEPA' },
  { id: 'train', label: 'AR Image' },
  { id: 'distill', label: 'Distill' },
  { id: 'datasets', label: 'Datasets' },
];

export default function TrainPanel() {
  const [sub, setSub] = useState<Sub>('jobs');
  return (
    <div className="flex flex-1 flex-col min-h-0">
      <nav className="border-b border-gray-700 px-3 py-2 flex gap-1 bg-gray-900">
        {SUB_TABS.map(({ id, label }) => (
          <button
            key={id}
            onClick={() => setSub(id)}
            className={`text-xs px-3 py-1 rounded-md ${
              sub === id ? 'bg-gray-700 text-gray-100' : 'text-gray-400 hover:text-gray-200'
            }`}
          >
            {label}
          </button>
        ))}
      </nav>
      <div className="flex-1 min-h-0 overflow-hidden">
        {sub === 'jobs' && <JobsView />}
        {sub === 'flow' && <TrainFlowForm onLaunched={() => setSub('jobs')} />}
        {sub === 'jepa' && <TrainJepaForm onLaunched={() => setSub('jobs')} />}
        {sub === 'train' && <TrainImageForm onLaunched={() => setSub('jobs')} />}
        {sub === 'distill' && <DistillForm onLaunched={() => setSub('jobs')} />}
        {sub === 'datasets' && <DatasetsView />}
      </div>
    </div>
  );
}

// ----------------------------------------------------------------------------

function JobsView() {
  const [jobs, setJobs] = useState<JobRow[]>([]);
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [detail, setDetail] = useState<JobRow | null>(null);
  const [log, setLog] = useState<string[]>([]);

  const refresh = useCallback(async () => {
    const list = await jobList(50);
    setJobs(list);
    if (selectedId == null && list.length > 0) setSelectedId(list[0].id);
  }, [selectedId]);

  useEffect(() => { refresh(); }, [refresh]);

  // Poll every 1.5s while there's an active job. When all done, slow down.
  useEffect(() => {
    const any = jobs.some((j) => j.status === 'running');
    const ms = any ? 1500 : 6000;
    const t = setInterval(refresh, ms);
    return () => clearInterval(t);
  }, [jobs, refresh]);

  useEffect(() => {
    if (selectedId == null) { setDetail(null); setLog([]); return; }
    let cancelled = false;
    const tick = async () => {
      try {
        const [d, l] = await Promise.all([jobGet(selectedId), jobLogTail(selectedId, 300)]);
        if (cancelled) return;
        setDetail(d);
        setLog(l);
      } catch {}
    };
    tick();
    const t = setInterval(tick, detail?.status === 'running' ? 1500 : 6000);
    return () => { cancelled = true; clearInterval(t); };
  }, [selectedId, detail?.status]);

  return (
    <div className="flex h-full">
      <aside className="w-72 flex flex-col border-r border-gray-700 bg-gray-900">
        <div className="px-3 py-2 border-b border-gray-700 text-xs font-medium text-gray-200">
          Recent jobs
        </div>
        <div className="flex-1 overflow-y-auto">
          {jobs.length === 0 && (
            <div className="px-3 py-6 text-xs text-gray-500">No jobs yet.</div>
          )}
          {jobs.map((j) => (
            <button
              key={j.id}
              onClick={() => setSelectedId(j.id)}
              className={`w-full text-left px-3 py-2 border-b border-gray-800 ${
                selectedId === j.id ? 'bg-gray-800' : 'hover:bg-gray-800/50'
              }`}
            >
              <div className="flex items-center gap-2 mb-0.5">
                <StatusChip status={j.status} />
                <span className="text-xs text-gray-300">{j.kind}</span>
              </div>
              <div className="text-sm text-gray-100 truncate">{j.label}</div>
              <div className="text-[10px] text-gray-500">
                {new Date(j.started_at * 1000).toLocaleString()}
              </div>
            </button>
          ))}
        </div>
      </aside>
      <section className="flex-1 flex flex-col min-w-0">
        {detail ? (
          <JobDetail row={detail} log={log} onAbort={async () => {
            await jobAbort(detail.id);
            refresh();
          }} />
        ) : (
          <div className="flex-1 flex items-center justify-center text-sm text-gray-500">
            Select a job to see details.
          </div>
        )}
      </section>
    </div>
  );
}

function StatusChip({ status }: { status: string }) {
  const map: Record<string, string> = {
    running:   'bg-blue-900/60 text-blue-200',
    completed: 'bg-emerald-900/60 text-emerald-200',
    failed:    'bg-red-900/60 text-red-200',
    aborted:   'bg-amber-900/60 text-amber-200',
  };
  return (
    <span className={`text-[10px] px-1.5 py-0.5 rounded ${map[status] ?? 'bg-gray-800 text-gray-300'}`}>
      {status}
    </span>
  );
}

function JobDetail({ row, log, onAbort }: { row: JobRow; log: string[]; onAbort: () => Promise<void> }) {
  const progress: JobProgress = (() => {
    try { return JSON.parse(row.progress); } catch { return {}; }
  })();
  const pct = progress.step != null && progress.total
    ? Math.min(100, (progress.step / progress.total) * 100)
    : null;
  return (
    <>
      <header className="px-4 py-3 border-b border-gray-700 flex items-center gap-3">
        <StatusChip status={row.status} />
        <div className="flex-1 min-w-0">
          <div className="text-base font-medium text-gray-100 truncate">{row.label}</div>
          <div className="text-[11px] text-gray-500 truncate">{row.command}</div>
        </div>
        {row.status === 'running' && (
          <button
            onClick={onAbort}
            className="text-xs px-2 py-1 rounded bg-amber-700 hover:bg-amber-600 text-amber-50"
          >
            Abort
          </button>
        )}
      </header>
      <div className="px-4 py-3 border-b border-gray-700 grid grid-cols-4 gap-3 text-xs">
        <Metric label="step" value={progress.step != null ? `${progress.step}${progress.total ? '/' + progress.total : ''}` : '—'} />
        <Metric label="loss" value={progress.loss != null ? progress.loss.toFixed(4) : '—'} />
        <Metric label="elapsed" value={progress.elapsed_s != null ? `${progress.elapsed_s.toFixed(1)}s` : '—'} />
        <Metric label="started" value={new Date(row.started_at * 1000).toLocaleTimeString()} />
      </div>
      {pct != null && (
        <div className="px-4 pt-2">
          <div className="w-full bg-gray-800 rounded h-1.5 overflow-hidden">
            <div className="bg-blue-500 h-full transition-all" style={{ width: `${pct}%` }} />
          </div>
        </div>
      )}
      <div className="flex-1 overflow-y-auto px-4 py-3">
        <pre className="text-[11px] text-gray-300 font-mono whitespace-pre-wrap leading-tight">
          {log.length === 0 ? '(no log yet)' : log.join('\n')}
        </pre>
      </div>
    </>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <div className="text-[10px] uppercase tracking-wide text-gray-500">{label}</div>
      <div className="text-sm text-gray-100 tabular-nums">{value}</div>
    </div>
  );
}

// ----------------------------------------------------------------------------

function TrainFlowForm({ onLaunched }: { onLaunched: () => void }) {
  const native = isTauri();
  const [useSynthetic, setUseSynthetic] = useState(false);
  const [form, setForm] = useState<JobTrainFlowArgs>({
    dataset: '',
    synthetic: 32,
    preset: 'pilot',
    out: 'flow_model.safetensors',
    steps: 1000,
    batch_size: 4,
    accumulate: 1,
    lr: 3e-4,
    log_every: 10,
    optimizer: 'adamw',
    mlp_type: 'swiglu',
    ph_layers: 2,
    ph_skew_rank: 8,
    ph_diss_rank: 8,
    ph_dt: 0.1,
    meanflow: false,
    meanflow_flow_ratio: 0.25,
    meanflow_span_adapter: false,
    gpu: false,
  });
  const [showExotic, setShowExotic] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const hasExoticConfig =
    (form.mlp_type != null && form.mlp_type !== 'swiglu')
    || !!form.meanflow
    || (form.optimizer != null && form.optimizer !== 'adamw')
    || (form.sinkhorn_ot ?? 0) > 0
    || (form.sigreg_weight ?? 0) > 0
    || (form.repa_weight ?? 0) > 0
    || (form.cayley_rank ?? 0) > 0
    || (form.ldr_rank ?? 0) > 0
    || (form.wy_rank ?? 0) > 0
    || (form.tropical_topk ?? 0) > 0;

  async function pick(field: 'dataset' | 'validation' | 'out' | 'resume' | 'binary_path') {
    if (!native) return;
    const { open, save } = await import('@tauri-apps/plugin-dialog');
    let picked: string | null = null;
    if (field === 'out') {
      const p = await save({ title: 'Output flow checkpoint', defaultPath: form.out });
      picked = typeof p === 'string' ? p : null;
    } else {
      const p = await open({ multiple: false, directory: false, title: field });
      picked = typeof p === 'string' ? p : null;
    }
    if (picked) setForm((f) => ({ ...f, [field]: picked }));
  }

  async function submit() {
    setErr(null);
    if (!useSynthetic && !(form.dataset || '').trim()) {
      setErr('dataset (.safetensors) is required unless synthetic mode is enabled');
      return;
    }
    if (useSynthetic && (!form.synthetic || form.synthetic <= 0)) {
      setErr('synthetic example count must be > 0');
      return;
    }
    setSubmitting(true);
    try {
      const mlpType = form.mlp_type || 'swiglu';
      const payload: JobTrainFlowArgs = {
        dataset: useSynthetic ? undefined : form.dataset?.trim(),
        synthetic: useSynthetic ? form.synthetic : undefined,
        validation: form.validation?.trim() || undefined,
        preset: form.preset && form.preset !== 'pilot' ? form.preset : undefined,
        out: form.out,
        steps: form.steps,
        batch_size: form.batch_size,
        accumulate: form.accumulate,
        lr: form.lr,
        log_every: form.log_every,
        seed: form.seed,
        resume: form.resume?.trim() || undefined,
        binary_path: form.binary_path?.trim() || undefined,
        label: form.label?.trim() || undefined,
        optimizer: form.optimizer && form.optimizer !== 'adamw' ? form.optimizer : undefined,
        sinkhorn_ot: form.sinkhorn_ot && form.sinkhorn_ot > 0 ? form.sinkhorn_ot : undefined,
        sigreg_weight: form.sigreg_weight && form.sigreg_weight > 0 ? form.sigreg_weight : undefined,
        repa_weight: form.repa_weight && form.repa_weight > 0 ? form.repa_weight : undefined,
        mlp_type: mlpType !== 'swiglu' ? mlpType : undefined,
        etf_bases: mlpType === 'etf' ? form.etf_bases : undefined,
        etf_topk: mlpType === 'etf' ? form.etf_topk : undefined,
        symplectic_layers: mlpType === 'symplectic' ? form.symplectic_layers : undefined,
        symplectic_dt: mlpType === 'symplectic' ? form.symplectic_dt : undefined,
        ph_layers: mlpType === 'port-hamiltonian' ? form.ph_layers : undefined,
        ph_skew_rank: mlpType === 'port-hamiltonian' ? form.ph_skew_rank : undefined,
        ph_diss_rank: mlpType === 'port-hamiltonian' ? form.ph_diss_rank : undefined,
        ph_dt: mlpType === 'port-hamiltonian' ? form.ph_dt : undefined,
        meanflow: form.meanflow ? true : undefined,
        meanflow_flow_ratio: form.meanflow ? form.meanflow_flow_ratio : undefined,
        meanflow_span_adapter: form.meanflow && form.meanflow_span_adapter ? true : undefined,
        cayley_rank: form.cayley_rank && form.cayley_rank > 0 ? form.cayley_rank : undefined,
        ldr_rank: form.ldr_rank && form.ldr_rank > 0 ? form.ldr_rank : undefined,
        wy_rank: form.wy_rank && form.wy_rank > 0 ? form.wy_rank : undefined,
        tropical_topk: form.tropical_topk && form.tropical_topk > 0 ? form.tropical_topk : undefined,
        gpu: form.gpu ? true : undefined,
      };
      await jobTrainFlow(payload);
      onLaunched();
    } catch (e) {
      const msg = (e && typeof e === 'object' && 'message' in e) ? (e as { message: string }).message : String(e);
      setErr(msg);
    } finally { setSubmitting(false); }
  }

  return (
    <div className="px-6 py-6 overflow-y-auto h-full">
      <h2 className="text-base font-medium text-gray-100 mb-1">Train Flow Image Transformer</h2>
      <p className="text-xs text-gray-500 mb-4">
        Spawns <code className="text-gray-300">flow_train</code> for continuous-latent Rectified Flow &amp;{' '}
        <strong className="text-gray-300">System M MeanFlow</strong> (1–2 step semigroup maps) with optional{' '}
        <strong className="text-gray-300">System V Port-Hamiltonian</strong> dissipative blocks.
      </p>

      <Row label="Label">
        <input value={form.label ?? ''} onChange={(e) => setForm({ ...form, label: e.target.value })}
          placeholder="auto" className={inputClass} />
      </Row>
      <Row label="Data source">
        <label className="flex items-center gap-2 text-xs text-gray-300 cursor-pointer">
          <input
            type="checkbox"
            checked={useSynthetic}
            onChange={(e) => setUseSynthetic(e.target.checked)}
            className="rounded border-gray-700 bg-gray-800"
          />
          <span>Use built-in synthetic 4-class dataset (CPU smoke / overfit test)</span>
        </label>
      </Row>
      {useSynthetic ? (
        <Row label="Synthetic examples" required>
          <input
            type="number"
            min={4}
            value={form.synthetic ?? 32}
            onChange={(e) => setForm({ ...form, synthetic: Number(e.target.value) })}
            className={inputClassNarrow}
          />
        </Row>
      ) : (
        <Row label="Dataset (.safetensors)" required>
          <input value={form.dataset ?? ''} onChange={(e) => setForm({ ...form, dataset: e.target.value })}
            placeholder="train_latents.safetensors" className={inputClass} />
          {native && <button type="button" onClick={() => pick('dataset')} className={pickClass}>pick…</button>}
        </Row>
      )}
      <Row label="Validation (optional)">
        <input value={form.validation ?? ''} onChange={(e) => setForm({ ...form, validation: e.target.value || undefined })}
          placeholder="val_latents.safetensors" className={inputClass} />
        {native && <button type="button" onClick={() => pick('validation')} className={pickClass}>pick…</button>}
      </Row>
      <Row label="Output checkpoint">
        <input value={form.out} onChange={(e) => setForm({ ...form, out: e.target.value })}
          className={inputClass} />
        {native && <button type="button" onClick={() => pick('out')} className={pickClass}>pick…</button>}
      </Row>
      <Row label="Preset">
        <select
          value={form.preset ?? 'pilot'}
          onChange={(e) => setForm({ ...form, preset: e.target.value })}
          className={inputClassNarrow}
        >
          <option value="pilot">pilot (~7M)</option>
          <option value="medium">medium (~22M)</option>
          <option value="baseline">baseline (~41M)</option>
        </select>
      </Row>
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 my-2">
        <Field label="steps">
          <input type="number" min={1} value={form.steps}
            onChange={(e) => setForm({ ...form, steps: Number(e.target.value) })}
            className={inputClassNarrow} />
        </Field>
        <Field label="batch size">
          <input type="number" min={1} value={form.batch_size ?? 4}
            onChange={(e) => setForm({ ...form, batch_size: Number(e.target.value) })}
            className={inputClassNarrow} />
        </Field>
        <Field label="accumulate">
          <input type="number" min={1} value={form.accumulate ?? 1}
            onChange={(e) => setForm({ ...form, accumulate: Number(e.target.value) })}
            className={inputClassNarrow} />
        </Field>
        <Field label="learning rate">
          <input type="number" step="0.0001" value={form.lr ?? 3e-4}
            onChange={(e) => setForm({ ...form, lr: Number(e.target.value) })}
            className={inputClassNarrow} />
        </Field>
      </div>
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mb-2">
        <Field label="log every">
          <input type="number" min={1} value={form.log_every ?? 10}
            onChange={(e) => setForm({ ...form, log_every: Number(e.target.value) })}
            className={inputClassNarrow} />
        </Field>
        <Field label="seed">
          <input type="number" value={form.seed ?? 42}
            onChange={(e) => setForm({ ...form, seed: Number(e.target.value) })}
            className={inputClassNarrow} />
        </Field>
        <Field label="optimizer">
          <select
            value={form.optimizer ?? 'adamw'}
            onChange={(e) => setForm({ ...form, optimizer: e.target.value })}
            className={inputClassNarrow}
          >
            <option value="adamw">AdamW</option>
            <option value="muon">Muon</option>
            <option value="zolotarev-muon">Zolotarev-Muon</option>
          </select>
        </Field>
      </div>
      <Row label="Resume from (optional)">
        <input value={form.resume ?? ''} onChange={(e) => setForm({ ...form, resume: e.target.value || undefined })}
          className={inputClass} />
        {native && <button type="button" onClick={() => pick('resume')} className={pickClass}>pick…</button>}
      </Row>
      <Row label="flow_train binary (override)">
        <input value={form.binary_path ?? ''} onChange={(e) => setForm({ ...form, binary_path: e.target.value || undefined })}
          placeholder="auto-locate via target/{release,debug}" className={inputClass} />
        {native && <button type="button" onClick={() => pick('binary_path')} className={pickClass}>pick…</button>}
      </Row>

      {/* Hardware Acceleration: Apple Silicon Metal GPU Training */}
      <div className="mt-4 pt-3 border-t border-gray-800 space-y-2">
        <label className="flex items-center gap-2 text-xs font-medium text-emerald-300 cursor-pointer">
          <input
            type="checkbox"
            checked={!!form.gpu}
            onChange={(e) => setForm({ ...form, gpu: e.target.checked })}
            className="rounded border-gray-700 bg-gray-800"
          />
          <span>Apple Silicon Metal GPU Training (<code>--gpu</code> — 11–19× speedup, full Metal forward + backward)</span>
        </label>
      </div>

      {/* System M: MeanFlow 1–2 Step */}
      <div className="mt-4 pt-3 border-t border-gray-800 space-y-2">
        <label className="flex items-center gap-2 text-xs font-medium text-gray-200 cursor-pointer">
          <input
            type="checkbox"
            checked={!!form.meanflow}
            onChange={(e) => setForm({ ...form, meanflow: e.target.checked })}
            className="rounded border-gray-700 bg-gray-800"
          />
          <span>MeanFlow 1–2 Step (System M — Start-Anchored Forward PDE)</span>
        </label>
        {form.meanflow && (
          <div className="pl-5 border-l border-blue-900/70 space-y-1">
            <Row label="Flow Ratio">
              <input
                type="number"
                step="0.05"
                min={0}
                max={1}
                value={form.meanflow_flow_ratio ?? 0.25}
                onChange={(e) => setForm({ ...form, meanflow_flow_ratio: Number(e.target.value) })}
                className={inputClassNarrow}
              />
              <span className="text-[11px] text-gray-500">boundary P(r == t), default 0.25</span>
            </Row>
            <Row label="Span Adapter">
              <label className="flex items-center gap-2 text-xs text-gray-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={!!form.meanflow_span_adapter}
                  onChange={(e) => setForm({ ...form, meanflow_span_adapter: e.target.checked })}
                  className="rounded border-gray-700 bg-gray-800"
                />
                <span>Enable zero-initialized (r, t, t − r) span modulation adapter</span>
              </label>
            </Row>
          </div>
        )}
      </div>

      {/* Collapsible Exotic LA & System V Port-Hamiltonian section */}
      <div className="mt-4 pt-3 border-t border-gray-800">
        <button
          type="button"
          onClick={() => setShowExotic((v) => !v)}
          className="flex items-center gap-2 text-xs text-gray-300 hover:text-gray-100 mb-2"
        >
          <span>{showExotic ? '▾' : '▸'} Exotic linear-algebra &amp; System V architecture</span>
          {hasExoticConfig && (
            <span className="inline-block w-1.5 h-1.5 rounded-full bg-emerald-400" title="Exotic architecture options active" />
          )}
        </button>

        {showExotic && (
          <div className="pl-3 border-l border-gray-800 space-y-1">
            <Row label="MLP architecture">
              <select
                value={form.mlp_type ?? 'swiglu'}
                onChange={(e) => setForm({ ...form, mlp_type: e.target.value })}
                className="w-72 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-sm text-gray-100"
              >
                <option value="swiglu">SwiGLU (default)</option>
                <option value="etf">Zero-Weight ETF (MUB Hadamard)</option>
                <option value="symplectic">Symplectic Sp(2n) (O(1) memory)</option>
                <option value="port-hamiltonian">Port-Hamiltonian (System V — Dissipative)</option>
              </select>
            </Row>

            {form.mlp_type === 'etf' && (
              <>
                <Row label="ETF MUB bases">
                  <input type="number" min={1} value={form.etf_bases ?? 8}
                    onChange={(e) => setForm({ ...form, etf_bases: Number(e.target.value) || undefined })}
                    className={inputClassNarrow} />
                  <span className="text-[11px] text-gray-500">default 8</span>
                </Row>
                <Row label="ETF active top-k">
                  <input type="number" min={0} value={form.etf_topk ?? 0}
                    onChange={(e) => setForm({ ...form, etf_topk: Number(e.target.value) || undefined })}
                    className={inputClassNarrow} />
                  <span className="text-[11px] text-gray-500">0 = dense</span>
                </Row>
              </>
            )}

            {form.mlp_type === 'symplectic' && (
              <>
                <Row label="Symplectic layers">
                  <input type="number" min={1} value={form.symplectic_layers ?? 4}
                    onChange={(e) => setForm({ ...form, symplectic_layers: Number(e.target.value) || undefined })}
                    className={inputClassNarrow} />
                  <span className="text-[11px] text-gray-500">leapfrog steps/block (default 4)</span>
                </Row>
                <Row label="Symplectic dt">
                  <input type="number" step="0.05" value={form.symplectic_dt ?? 0.25}
                    onChange={(e) => setForm({ ...form, symplectic_dt: Number(e.target.value) })}
                    className={inputClassNarrow} />
                  <span className="text-[11px] text-gray-500">default 0.25</span>
                </Row>
              </>
            )}

            {form.mlp_type === 'port-hamiltonian' && (
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 my-2 pl-2 border-l border-emerald-900/60">
                <Field label="PH layers">
                  <input type="number" min={1} value={form.ph_layers ?? 2}
                    onChange={(e) => setForm({ ...form, ph_layers: Number(e.target.value) || undefined })}
                    className={inputClassNarrow} />
                </Field>
                <Field label="PH skew rank">
                  <input type="number" min={0} value={form.ph_skew_rank ?? 8}
                    onChange={(e) => setForm({ ...form, ph_skew_rank: Number(e.target.value) })}
                    className={inputClassNarrow} />
                </Field>
                <Field label="PH diss rank">
                  <input type="number" min={0} value={form.ph_diss_rank ?? 8}
                    onChange={(e) => setForm({ ...form, ph_diss_rank: Number(e.target.value) })}
                    className={inputClassNarrow} />
                </Field>
                <Field label="PH dt">
                  <input type="number" step="0.05" min={0.001} value={form.ph_dt ?? 0.1}
                    onChange={(e) => setForm({ ...form, ph_dt: Number(e.target.value) })}
                    className={inputClassNarrow} />
                </Field>
              </div>
            )}

            <div className="grid grid-cols-3 gap-3 my-2">
              <Field label="Sinkhorn OT eps">
                <input type="number" step="0.05" min={0} value={form.sinkhorn_ot ?? 0}
                  onChange={(e) => setForm({ ...form, sinkhorn_ot: Number(e.target.value) || undefined })}
                  className={inputClassNarrow} />
              </Field>
              <Field label="SIGReg weight">
                <input type="number" step="0.05" min={0} value={form.sigreg_weight ?? 0}
                  onChange={(e) => setForm({ ...form, sigreg_weight: Number(e.target.value) || undefined })}
                  className={inputClassNarrow} />
              </Field>
              <Field label="REPA weight">
                <input type="number" step="0.05" min={0} value={form.repa_weight ?? 0}
                  onChange={(e) => setForm({ ...form, repa_weight: Number(e.target.value) || undefined })}
                  className={inputClassNarrow} />
              </Field>
            </div>

            <Row label="Cayley SO(d) rotor rank">
              <input type="number" min={0} value={form.cayley_rank ?? 0}
                onChange={(e) => setForm({ ...form, cayley_rank: Number(e.target.value) || undefined })}
                className={inputClassNarrow} />
              <span className="text-[11px] text-gray-500">non-Abelian half-rank (0 = off)</span>
            </Row>
            <Row label="LDR FFT o_proj rank">
              <input type="number" min={0} value={form.ldr_rank ?? 0}
                onChange={(e) => setForm({ ...form, ldr_rank: Number(e.target.value) || undefined })}
                className={inputClassNarrow} />
              <span className="text-[11px] text-gray-500">displacement rank (0 = dense)</span>
            </Row>
            <Row label="Compact WY rank">
              <input type="number" min={0} value={form.wy_rank ?? 0}
                onChange={(e) => setForm({ ...form, wy_rank: Number(e.target.value) || undefined })}
                className={inputClassNarrow} />
              <span className="text-[11px] text-gray-500">outlier preconditioner (0 = off)</span>
            </Row>
            <Row label="Tropical attn top-k">
              <input type="number" min={0} value={form.tropical_topk ?? 0}
                onChange={(e) => setForm({ ...form, tropical_topk: Number(e.target.value) || undefined })}
                className={inputClassNarrow} />
              <span className="text-[11px] text-gray-500">(max, +) candidate cap (0 = dense)</span>
            </Row>
          </div>
        )}
      </div>

      {err && <div className="mt-3 text-xs px-3 py-2 rounded bg-red-900/40 text-red-200">{err}</div>}
      <div className="mt-4 flex items-center gap-3">
        <button
          onClick={submit}
          disabled={submitting}
          className="text-sm px-3 py-1.5 rounded bg-blue-700 hover:bg-blue-600 disabled:bg-gray-800 text-gray-100"
        >
          {submitting ? 'starting…' : 'Start Flow training'}
        </button>
      </div>
    </div>
  );
}

// ----------------------------------------------------------------------------

function TrainJepaForm({ onLaunched }: { onLaunched: () => void }) {
  const native = isTauri();
  const [form, setForm] = useState<JobTrainJepaArgs>({
    jepa_dim: 64,
    jepa_steps: 200,
    jepa_sigreg_weight: 1.0,
    jepa_sinkhorn_eps: 0.1,
    batch_size: 48,
    lr: 0.015,
    seed: 2026,
    jepa_kalman_dim: 32,
    jepa_schur_ssm_rank: 12,
    jepa_sylvester_lambda: 0.5,
    jepa_ph_steps: 60,
  });
  const [err, setErr] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  async function pickBinary() {
    if (!native) return;
    const { open } = await import('@tauri-apps/plugin-dialog');
    const picked = await open({ multiple: false, directory: false, title: 'jepa_train binary' });
    if (typeof picked === 'string') setForm((f) => ({ ...f, binary_path: picked }));
  }

  async function submit() {
    setErr(null);
    setSubmitting(true);
    try {
      const payload: JobTrainJepaArgs = {
        label: form.label?.trim() || undefined,
        jepa_dim: form.jepa_dim,
        jepa_steps: form.jepa_steps,
        jepa_sigreg_weight: form.jepa_sigreg_weight,
        jepa_sinkhorn_eps: form.jepa_sinkhorn_eps,
        batch_size: form.batch_size,
        lr: form.lr,
        seed: form.seed,
        jepa_kalman_dim: form.jepa_kalman_dim,
        jepa_schur_ssm_rank: form.jepa_schur_ssm_rank,
        jepa_sylvester_lambda: form.jepa_sylvester_lambda,
        jepa_ph_steps: form.jepa_ph_steps,
        binary_path: form.binary_path?.trim() || undefined,
      };
      await jobTrainJepa(payload);
      onLaunched();
    } catch (e) {
      const msg = (e && typeof e === 'object' && 'message' in e) ? (e as { message: string }).message : String(e);
      setErr(msg);
    } finally { setSubmitting(false); }
  }

  return (
    <div className="px-6 py-6 overflow-y-auto h-full">
      <h2 className="text-base font-medium text-gray-100 mb-1">
        JEPA World Model (Systems A–D + N, T, U, V)
      </h2>
      <p className="text-xs text-gray-500 mb-4">
        Spawns <code className="text-gray-300">jepa_train</code>: Koopman-JEPA (zero EMA teacher),
        SIGReg-ETF + Leech Λ₂₄ SQNR, Log-Sinkhorn Schrödinger Bridge, BAOAB planning, plus
        JL Kalman (N), Balanced Truncation SSM (T), Sylvester alignment (U), and Port-Hamiltonian refiner (V).
      </p>

      <Row label="Label">
        <input value={form.label ?? ''} onChange={(e) => setForm({ ...form, label: e.target.value })}
          placeholder="auto" className={inputClass} />
      </Row>

      <div className="text-xs font-medium text-gray-300 mt-3 mb-2">Core JEPA (Systems A–D)</div>
      <div className="pl-3 border-l border-gray-800 space-y-1">
        <Row label="Latent dim">
          <input type="number" min={4} value={form.jepa_dim ?? 64}
            onChange={(e) => setForm({ ...form, jepa_dim: Number(e.target.value) })}
            className={inputClassNarrow} />
          <span className="text-[11px] text-gray-500">power of 2 ≥ 4 activates Analytic Kerdock ETF</span>
        </Row>
        <Row label="Steps">
          <input type="number" min={1} value={form.jepa_steps ?? 200}
            onChange={(e) => setForm({ ...form, jepa_steps: Number(e.target.value) })}
            className={inputClassNarrow} />
        </Row>
        <Row label="SIGReg weight">
          <input type="number" step="0.1" min={0} value={form.jepa_sigreg_weight ?? 1.0}
            onChange={(e) => setForm({ ...form, jepa_sigreg_weight: Number(e.target.value) })}
            className={inputClassNarrow} />
          <span className="text-[11px] text-gray-500">isotropic Gaussianity regularizer (default 1.0)</span>
        </Row>
        <Row label="Sinkhorn eps">
          <input type="number" step="0.01" min={0.001} value={form.jepa_sinkhorn_eps ?? 0.1}
            onChange={(e) => setForm({ ...form, jepa_sinkhorn_eps: Number(e.target.value) })}
            className={inputClassNarrow} />
          <span className="text-[11px] text-gray-500">Log-Sinkhorn OT temperature (default 0.1)</span>
        </Row>
        <div className="grid grid-cols-3 gap-3 py-1">
          <Field label="batch size">
            <input type="number" min={1} value={form.batch_size ?? 48}
              onChange={(e) => setForm({ ...form, batch_size: Number(e.target.value) })}
              className={inputClassNarrow} />
          </Field>
          <Field label="learning rate">
            <input type="number" step="0.001" value={form.lr ?? 0.015}
              onChange={(e) => setForm({ ...form, lr: Number(e.target.value) })}
              className={inputClassNarrow} />
          </Field>
          <Field label="seed">
            <input type="number" value={form.seed ?? 2026}
              onChange={(e) => setForm({ ...form, seed: Number(e.target.value) })}
              className={inputClassNarrow} />
          </Field>
        </div>
      </div>

      <div className="text-xs font-medium text-gray-300 mt-4 mb-2">World-Model Stages (Systems N, T, U, V)</div>
      <div className="pl-3 border-l border-emerald-900/70 space-y-1">
        <Row label="JL Kalman dim (System N)">
          <input type="number" min={1} value={form.jepa_kalman_dim ?? 32}
            onChange={(e) => setForm({ ...form, jepa_kalman_dim: Number(e.target.value) })}
            className={inputClassNarrow} />
          <span className="text-[11px] text-gray-500">--kalman-dim (default 32)</span>
        </Row>
        <Row label="Balanced Trunc. SSM rank (T)">
          <input type="number" min={1} value={form.jepa_schur_ssm_rank ?? 12}
            onChange={(e) => setForm({ ...form, jepa_schur_ssm_rank: Number(e.target.value) })}
            className={inputClassNarrow} />
          <span className="text-[11px] text-gray-500">--schur-ssm-rank (default 12)</span>
        </Row>
        <Row label="Sylvester λ (System U)">
          <input type="number" step="0.05" min={0} value={form.jepa_sylvester_lambda ?? 0.5}
            onChange={(e) => setForm({ ...form, jepa_sylvester_lambda: Number(e.target.value) })}
            className={inputClassNarrow} />
          <span className="text-[11px] text-gray-500">--sylvester-lambda (default 0.5)</span>
        </Row>
        <Row label="Port-Hamiltonian steps (V)">
          <input type="number" min={0} value={form.jepa_ph_steps ?? 60}
            onChange={(e) => setForm({ ...form, jepa_ph_steps: Number(e.target.value) })}
            className={inputClassNarrow} />
          <span className="text-[11px] text-gray-500">--ph-steps refiner steps (default 60)</span>
        </Row>
      </div>

      <div className="mt-3">
        <Row label="jepa_train binary (override)">
          <input value={form.binary_path ?? ''} onChange={(e) => setForm({ ...form, binary_path: e.target.value || undefined })}
            placeholder="auto-locate via target/{release,debug}" className={inputClass} />
          {native && <button type="button" onClick={pickBinary} className={pickClass}>pick…</button>}
        </Row>
      </div>

      {err && <div className="mt-3 text-xs px-3 py-2 rounded bg-red-900/40 text-red-200">{err}</div>}
      <div className="mt-4 flex items-center gap-3">
        <button
          onClick={submit}
          disabled={submitting}
          className="text-sm px-3 py-1.5 rounded bg-blue-700 hover:bg-blue-600 disabled:bg-gray-800 text-gray-100"
        >
          {submitting ? 'starting…' : 'Start JEPA run'}
        </button>
      </div>
    </div>
  );
}

// ----------------------------------------------------------------------------

function TrainImageForm({ onLaunched }: { onLaunched: () => void }) {
  const [form, setForm] = useState<JobTrainImageArgs>({
    manifest: '', out: 'klearu_image.safetensors', steps: 10000, lr: 3e-4, log_every: 100,
    mlp_type: 'swiglu',
  });
  const [showExotic, setShowExotic] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const hasExoticConfig =
    (form.mlp_type != null && form.mlp_type !== 'swiglu')
    || (form.cayley_rank ?? 0) > 0
    || (form.ldr_rank ?? 0) > 0
    || (form.wy_rank ?? 0) > 0
    || (form.tropical_topk ?? 0) > 0;

  async function pick(field: 'manifest' | 'out' | 'resume' | 'bpe' | 'binary_path', isDir = false) {
    const { open, save } = await import('@tauri-apps/plugin-dialog');
    let picked: string | null = null;
    if (field === 'out') {
      const p = await save({ title: 'Output checkpoint', defaultPath: form.out });
      picked = typeof p === 'string' ? p : null;
    } else {
      const p = await open({ multiple: false, directory: isDir, title: field });
      picked = typeof p === 'string' ? p : null;
    }
    if (picked) setForm((f) => ({ ...f, [field]: picked }));
  }

  async function submit() {
    setErr(null);
    if (!form.manifest) { setErr('manifest is required'); return; }
    setSubmitting(true);
    try {
      const mlpType = form.mlp_type || 'swiglu';
      const payload: JobTrainImageArgs = {
        manifest: form.manifest,
        out: form.out,
        steps: form.steps,
        lr: form.lr,
        log_every: form.log_every,
        seed: form.seed,
        resume: form.resume,
        bpe: form.bpe,
        binary_path: form.binary_path,
        label: form.label,
        mlp_type: mlpType !== 'swiglu' ? mlpType : undefined,
        etf_bases: mlpType === 'etf' ? form.etf_bases : undefined,
        etf_topk: mlpType === 'etf' ? form.etf_topk : undefined,
        symplectic_layers: mlpType === 'symplectic' ? form.symplectic_layers : undefined,
        symplectic_dt: mlpType === 'symplectic' ? form.symplectic_dt : undefined,
        cayley_rank: form.cayley_rank && form.cayley_rank > 0 ? form.cayley_rank : undefined,
        ldr_rank: form.ldr_rank && form.ldr_rank > 0 ? form.ldr_rank : undefined,
        wy_rank: form.wy_rank && form.wy_rank > 0 ? form.wy_rank : undefined,
        tropical_topk: form.tropical_topk && form.tropical_topk > 0 ? form.tropical_topk : undefined,
      };
      await jobTrainImage(payload);
      onLaunched();
    } catch (e) {
      const msg = (e && typeof e === 'object' && 'message' in e) ? (e as { message: string }).message : String(e);
      setErr(msg);
    } finally { setSubmitting(false); }
  }

  return (
    <div className="px-6 py-6 overflow-y-auto h-full">
      <h2 className="text-base font-medium text-gray-100 mb-1">Train klearu-image transformer</h2>
      <p className="text-xs text-gray-500 mb-4">
        Spawns <code className="text-gray-300">img_train</code>. The manifest must be JSONL with
        {' '}<code>caption</code> + <code>image_tokens</code> per line.
      </p>
      <Row label="Label">
        <input value={form.label ?? ''} onChange={(e) => setForm({ ...form, label: e.target.value })}
          placeholder="auto" className={inputClass} />
      </Row>
      <Row label="Manifest (.jsonl)" required>
        <input value={form.manifest} onChange={(e) => setForm({ ...form, manifest: e.target.value })}
          className={inputClass} />
        <button onClick={() => pick('manifest')} className={pickClass}>pick…</button>
      </Row>
      <Row label="Output checkpoint">
        <input value={form.out} onChange={(e) => setForm({ ...form, out: e.target.value })}
          className={inputClass} />
        <button onClick={() => pick('out')} className={pickClass}>pick…</button>
      </Row>
      <Row label="Steps">
        <input type="number" value={form.steps} onChange={(e) => setForm({ ...form, steps: Number(e.target.value) })}
          className={inputClassNarrow} />
      </Row>
      <Row label="Learning rate">
        <input type="number" step="0.0001" value={form.lr} onChange={(e) => setForm({ ...form, lr: Number(e.target.value) })}
          className={inputClassNarrow} />
      </Row>
      <Row label="Log every">
        <input type="number" value={form.log_every} onChange={(e) => setForm({ ...form, log_every: Number(e.target.value) })}
          className={inputClassNarrow} />
      </Row>
      <Row label="Seed">
        <input type="number" value={form.seed ?? 42} onChange={(e) => setForm({ ...form, seed: Number(e.target.value) })}
          className={inputClassNarrow} />
      </Row>
      <Row label="Resume from (optional)">
        <input value={form.resume ?? ''} onChange={(e) => setForm({ ...form, resume: e.target.value || undefined })}
          className={inputClass} />
        <button onClick={() => pick('resume')} className={pickClass}>pick…</button>
      </Row>
      <Row label="BPE tokenizer.json (optional)">
        <input value={form.bpe ?? ''} onChange={(e) => setForm({ ...form, bpe: e.target.value || undefined })}
          className={inputClass} />
        <button onClick={() => pick('bpe')} className={pickClass}>pick…</button>
      </Row>
      <Row label="img_train binary (override)">
        <input value={form.binary_path ?? ''} onChange={(e) => setForm({ ...form, binary_path: e.target.value || undefined })}
          placeholder="auto-locate via target/{release,debug}" className={inputClass} />
        <button onClick={() => pick('binary_path')} className={pickClass}>pick…</button>
      </Row>

      {/* Collapsible Exotic linear-algebra architecture section */}
      <div className="mt-4 pt-3 border-t border-gray-800">
        <button
          type="button"
          onClick={() => setShowExotic((v) => !v)}
          className="flex items-center gap-2 text-xs text-gray-300 hover:text-gray-100 mb-2"
        >
          <span>{showExotic ? '▾' : '▸'} Exotic linear-algebra architecture</span>
          {hasExoticConfig && (
            <span className="inline-block w-1.5 h-1.5 rounded-full bg-emerald-400" title="Exotic architecture options active" />
          )}
        </button>

        {showExotic && (
          <div className="pl-3 border-l border-gray-800 space-y-1">
            <Row label="MLP architecture">
              <select
                value={form.mlp_type ?? 'swiglu'}
                onChange={(e) => setForm({ ...form, mlp_type: e.target.value })}
                className="w-64 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-sm text-gray-100"
              >
                <option value="swiglu">SwiGLU (default)</option>
                <option value="etf">Zero-Weight ETF (MUB Hadamard)</option>
                <option value="symplectic">Symplectic Sp(2n) (O(1) memory)</option>
              </select>
            </Row>

            {form.mlp_type === 'etf' && (
              <>
                <Row label="ETF MUB bases">
                  <input
                    type="number"
                    min={1}
                    value={form.etf_bases ?? 8}
                    onChange={(e) => setForm({ ...form, etf_bases: Number(e.target.value) || undefined })}
                    className={inputClassNarrow}
                  />
                  <span className="text-[11px] text-gray-500">default 8</span>
                </Row>
                <Row label="ETF active top-k">
                  <input
                    type="number"
                    min={0}
                    value={form.etf_topk ?? 0}
                    onChange={(e) => setForm({ ...form, etf_topk: Number(e.target.value) || undefined })}
                    className={inputClassNarrow}
                  />
                  <span className="text-[11px] text-gray-500">0 = dense</span>
                </Row>
              </>
            )}

            {form.mlp_type === 'symplectic' && (
              <>
                <Row label="Symplectic layers">
                  <input
                    type="number"
                    min={1}
                    value={form.symplectic_layers ?? 4}
                    onChange={(e) => setForm({ ...form, symplectic_layers: Number(e.target.value) || undefined })}
                    className={inputClassNarrow}
                  />
                  <span className="text-[11px] text-gray-500">leapfrog steps/block (default 4)</span>
                </Row>
                <Row label="Symplectic dt">
                  <input
                    type="number"
                    step="0.05"
                    value={form.symplectic_dt ?? 0.25}
                    onChange={(e) => setForm({ ...form, symplectic_dt: Number(e.target.value) })}
                    className={inputClassNarrow}
                  />
                  <span className="text-[11px] text-gray-500">default 0.25</span>
                </Row>
              </>
            )}

            <Row label="Cayley SO(d) rotor rank">
              <input
                type="number"
                min={0}
                value={form.cayley_rank ?? 0}
                onChange={(e) => setForm({ ...form, cayley_rank: Number(e.target.value) || undefined })}
                className={inputClassNarrow}
              />
              <span className="text-[11px] text-gray-500">non-Abelian half-rank (0 = off)</span>
            </Row>
            <Row label="LDR FFT o_proj rank">
              <input
                type="number"
                min={0}
                value={form.ldr_rank ?? 0}
                onChange={(e) => setForm({ ...form, ldr_rank: Number(e.target.value) || undefined })}
                className={inputClassNarrow}
              />
              <span className="text-[11px] text-gray-500">displacement rank (0 = dense)</span>
            </Row>
            <Row label="Compact WY rank">
              <input
                type="number"
                min={0}
                value={form.wy_rank ?? 0}
                onChange={(e) => setForm({ ...form, wy_rank: Number(e.target.value) || undefined })}
                className={inputClassNarrow}
              />
              <span className="text-[11px] text-gray-500">outlier preconditioner (0 = off)</span>
            </Row>
            <Row label="Tropical attn top-k">
              <input
                type="number"
                min={0}
                value={form.tropical_topk ?? 0}
                onChange={(e) => setForm({ ...form, tropical_topk: Number(e.target.value) || undefined })}
                className={inputClassNarrow}
              />
              <span className="text-[11px] text-gray-500">(max, +) candidate cap (0 = dense)</span>
            </Row>
          </div>
        )}
      </div>

      {err && <div className="mt-3 text-xs px-3 py-2 rounded bg-red-900/40 text-red-200">{err}</div>}
      <div className="mt-4 flex items-center gap-3">
        <button
          onClick={submit}
          disabled={submitting}
          className="text-sm px-3 py-1.5 rounded bg-blue-700 hover:bg-blue-600 disabled:bg-gray-800 text-gray-100"
        >
          {submitting ? 'starting…' : 'Start training'}
        </button>
      </div>
    </div>
  );
}

// ----------------------------------------------------------------------------

function DistillForm({ onLaunched }: { onLaunched: () => void }) {
  const [form, setForm] = useState<JobDistillArgs>({
    prompts: '', sdxl: '', out_dir: '', n_images: 1, steps: 30, guidance: 7.5, seed: 42,
  });
  const [err, setErr] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  async function pick(field: keyof JobDistillArgs, isDir = false) {
    const { open, save } = await import('@tauri-apps/plugin-dialog');
    let picked: string | null = null;
    if (field === 'out_dir') {
      const p = await open({ directory: true, multiple: false, title: 'Output directory' });
      picked = typeof p === 'string' ? p : null;
    } else {
      const p = await open({ multiple: false, directory: isDir, title: String(field) });
      picked = typeof p === 'string' ? p : null;
    }
    if (picked) setForm((f) => ({ ...f, [field]: picked }) as JobDistillArgs);
    void save; // unused branch placeholder
  }

  async function submit() {
    setErr(null);
    if (!form.prompts || !form.sdxl || !form.out_dir) {
      setErr('prompts, sdxl, and out_dir are required'); return;
    }
    setSubmitting(true);
    try { await jobDistill(form); onLaunched(); }
    catch (e) {
      const msg = (e && typeof e === 'object' && 'message' in e) ? (e as { message: string }).message : String(e);
      setErr(msg);
    } finally { setSubmitting(false); }
  }

  return (
    <div className="px-6 py-6 overflow-y-auto h-full">
      <h2 className="text-base font-medium text-gray-100 mb-1">Distill from SDXL</h2>
      <p className="text-xs text-gray-500 mb-4">
        Drives <code className="text-gray-300">scripts/distill_from_sdxl.py</code> end-to-end:
        planner LLM → SDXL → optional DaViT filter → captions.jsonl + image dir.
        Output then feeds <code>scripts/encode_images.py</code> or <code>vqvae_encode.py</code>.
      </p>
      <Row label="Label">
        <input value={form.label ?? ''} onChange={(e) => setForm({ ...form, label: e.target.value })} className={inputClass} />
      </Row>
      <Row label="Prompts file" required>
        <input value={form.prompts} onChange={(e) => setForm({ ...form, prompts: e.target.value })} className={inputClass} />
        <button onClick={() => pick('prompts')} className={pickClass}>pick…</button>
      </Row>
      <Row label="SDXL checkpoint or dir" required>
        <input value={form.sdxl} onChange={(e) => setForm({ ...form, sdxl: e.target.value })} className={inputClass} />
        <button onClick={() => pick('sdxl')} className={pickClass}>pick…</button>
      </Row>
      <Row label="Output dir" required>
        <input value={form.out_dir} onChange={(e) => setForm({ ...form, out_dir: e.target.value })} className={inputClass} />
        <button onClick={() => pick('out_dir', true)} className={pickClass}>pick…</button>
      </Row>
      <Row label="Planner binary (optional)">
        <input value={form.planner_bin ?? ''} onChange={(e) => setForm({ ...form, planner_bin: e.target.value || undefined })}
          placeholder="e.g. target/release/plan_prompts" className={inputClass} />
        <button onClick={() => pick('planner_bin')} className={pickClass}>pick…</button>
      </Row>
      <Row label="DaViT filter (optional)">
        <input value={form.davit_model ?? ''} onChange={(e) => setForm({ ...form, davit_model: e.target.value || undefined })}
          placeholder="timm model id or dir" className={inputClass} />
      </Row>
      <Row label="DaViT min-conf">
        <input type="number" step="0.01" value={form.davit_conf ?? 0.15}
          onChange={(e) => setForm({ ...form, davit_conf: Number(e.target.value) })} className={inputClassNarrow} />
      </Row>
      <div className="grid grid-cols-4 gap-3 mt-2">
        <Field label="images/prompt">
          <input type="number" value={form.n_images ?? 1} onChange={(e) => setForm({ ...form, n_images: Number(e.target.value) })}
            className={inputClassNarrow} />
        </Field>
        <Field label="steps">
          <input type="number" value={form.steps ?? 30} onChange={(e) => setForm({ ...form, steps: Number(e.target.value) })}
            className={inputClassNarrow} />
        </Field>
        <Field label="guidance">
          <input type="number" step="0.1" value={form.guidance ?? 7.5} onChange={(e) => setForm({ ...form, guidance: Number(e.target.value) })}
            className={inputClassNarrow} />
        </Field>
        <Field label="seed">
          <input type="number" value={form.seed ?? 42} onChange={(e) => setForm({ ...form, seed: Number(e.target.value) })}
            className={inputClassNarrow} />
        </Field>
      </div>
      <Row label="Max prompts (cap)">
        <input type="number" value={form.max_prompts ?? 0} onChange={(e) => setForm({ ...form, max_prompts: Number(e.target.value) || undefined })}
          className={inputClassNarrow} placeholder="all" />
      </Row>

      {err && <div className="mt-3 text-xs px-3 py-2 rounded bg-red-900/40 text-red-200">{err}</div>}
      <div className="mt-4 flex items-center gap-3">
        <button
          onClick={submit}
          disabled={submitting}
          className="text-sm px-3 py-1.5 rounded bg-blue-700 hover:bg-blue-600 disabled:bg-gray-800 text-gray-100"
        >
          {submitting ? 'starting…' : 'Start distillation'}
        </button>
      </div>
    </div>
  );
}

// ----------------------------------------------------------------------------

function DatasetsView() {
  const [datasets, setDatasets] = useState<DatasetRow[]>([]);
  const [editing, setEditing] = useState<DatasetRow | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try { setDatasets(await datasetList()); } catch (e) { setErr(String(e)); }
  }, []);
  useEffect(() => { refresh(); }, [refresh]);

  function newDataset(): DatasetRow {
    return {
      id: 0, name: '', description: '', kind: 'images', path: '',
      item_count: 0, created_at: 0, updated_at: 0,
    };
  }

  async function save(d: DatasetRow) {
    setErr(null);
    try {
      await datasetUpsert({
        id: d.id === 0 ? undefined : d.id,
        name: d.name,
        description: d.description,
        kind: d.kind as DatasetKind,
        path: d.path,
      });
      setEditing(null);
      refresh();
    } catch (e) {
      const msg = (e && typeof e === 'object' && 'message' in e) ? (e as { message: string }).message : String(e);
      setErr(msg);
    }
  }

  async function remove(id: number) {
    if (!confirm('Delete this dataset record? (files on disk are NOT removed.)')) return;
    await datasetDelete(id);
    refresh();
  }

  return (
    <div className="flex h-full">
      <aside className="w-72 flex flex-col border-r border-gray-700 bg-gray-900">
        <div className="flex items-center px-3 py-2 border-b border-gray-700 text-xs">
          <span className="font-medium text-gray-200">Datasets</span>
          <button
            onClick={() => setEditing(newDataset())}
            className="ml-auto text-gray-400 hover:text-gray-100 px-2 py-0.5 rounded hover:bg-gray-800"
            title="Register a dataset"
          >+</button>
        </div>
        <div className="flex-1 overflow-y-auto">
          {datasets.length === 0 && (
            <div className="px-3 py-6 text-xs text-gray-500">No datasets registered.</div>
          )}
          {datasets.map((d) => (
            <button
              key={d.id}
              onClick={() => setEditing(d)}
              className={`w-full text-left px-3 py-2 border-b border-gray-800 ${
                editing?.id === d.id ? 'bg-gray-800' : 'hover:bg-gray-800/50'
              }`}
            >
              <div className="text-sm text-gray-100 truncate">{d.name}</div>
              <div className="text-[10px] text-gray-500">{d.kind} · {d.item_count} items</div>
            </button>
          ))}
        </div>
        {err && <div className="px-3 py-1 text-[11px] bg-red-900/40 text-red-200">{err}</div>}
      </aside>
      <section className="flex-1 min-w-0">
        {editing ? (
          <DatasetEditor
            initial={editing}
            onCancel={() => setEditing(null)}
            onSave={save}
            onDelete={editing.id !== 0 ? () => remove(editing.id) : undefined}
          />
        ) : (
          <div className="flex-1 flex items-center justify-center text-sm text-gray-500 h-full">
            Select a dataset, or click + to register a new one.
          </div>
        )}
      </section>
    </div>
  );
}

function DatasetEditor({ initial, onCancel, onSave, onDelete }: {
  initial: DatasetRow;
  onCancel: () => void;
  onSave: (d: DatasetRow) => Promise<void>;
  onDelete?: () => void;
}) {
  const [d, setD] = useState(initial);
  return (
    <div className="px-6 py-6">
      <Row label="Name" required>
        <input value={d.name} onChange={(e) => setD({ ...d, name: e.target.value })} className={inputClass} />
      </Row>
      <Row label="Kind">
        <select
          value={d.kind}
          onChange={(e) => setD({ ...d, kind: e.target.value })}
          className={inputClassNarrow}
        >
          <option value="images">images (directory)</option>
          <option value="manifest">manifest (.jsonl)</option>
          <option value="vae-tokens">vae-tokens (.jsonl)</option>
        </select>
      </Row>
      <Row label="Path" required>
        <input value={d.path} onChange={(e) => setD({ ...d, path: e.target.value })} className={inputClass} />
        <button
          onClick={async () => {
            const { open } = await import('@tauri-apps/plugin-dialog');
            const isDir = d.kind === 'images';
            const picked = await open({ multiple: false, directory: isDir, title: 'Pick dataset' });
            if (typeof picked === 'string') setD({ ...d, path: picked });
          }}
          className={pickClass}
        >pick…</button>
      </Row>
      <Row label="Description">
        <textarea
          value={d.description}
          onChange={(e) => setD({ ...d, description: e.target.value })}
          rows={2}
          className={`${inputClass} resize-y min-h-[44px]`}
        />
      </Row>
      <div className="mt-4 flex items-center gap-3">
        <button
          onClick={() => onSave(d)}
          disabled={!d.name || !d.path}
          className="text-sm px-3 py-1.5 rounded bg-blue-700 hover:bg-blue-600 disabled:bg-gray-800 text-gray-100"
        >
          Save
        </button>
        <button onClick={onCancel} className="text-sm px-3 py-1.5 rounded bg-gray-700 hover:bg-gray-600 text-gray-100">
          Cancel
        </button>
        {onDelete && (
          <button onClick={onDelete} className="ml-auto text-sm px-3 py-1.5 rounded bg-red-900/60 hover:bg-red-900 text-red-200">
            Delete
          </button>
        )}
      </div>
    </div>
  );
}

// ---- shared form bits ------------------------------------------------------

const inputClass = 'flex-1 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-sm text-gray-100';
const inputClassNarrow = 'w-32 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-sm text-gray-100';
const pickClass = 'text-xs px-2 py-1 rounded bg-gray-700 hover:bg-gray-600 text-gray-100';

function Row({ label, required, children }: { label: string; required?: boolean; children: React.ReactNode }) {
  return (
    <div className="flex items-center gap-2 mb-2">
      <label className="text-xs text-gray-300 w-44 shrink-0">
        {label}{required && <span className="text-red-400"> *</span>}
      </label>
      {children}
    </div>
  );
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="flex flex-col">
      <span className="text-[10px] uppercase tracking-wide text-gray-500 mb-0.5">{label}</span>
      {children}
    </div>
  );
}
