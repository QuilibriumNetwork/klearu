// Image generation panel: settings (checkpoint + tokenizer paths), prompt
// composer, live progress, recent-images gallery, and a full-window
// carousel lightbox.

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  imageCheckpointInfo,
  imageClassifyPaths,
  imageDelete,
  imageScanFolder,
  imageSrc,
  isTauri,
  settingsGet,
  settingsSet,
  videoGenerate,
  type CheckpointInfo,
  type DiscoveredModelFile,
  type GenEvent,
  type SlotStatus,
  type StoredImage,
  type VideoGenerateRequest,
  type WanVideoGenerateRequest,
} from '../lib/tauri';
import { useImageGen } from '../hooks/useImageGen';
import FeedbackButtons from './FeedbackButtons';

const SETTING_KEYS = [
  'image.sd_generate_path',
  'image.checkpoint',
  'image.tokenizer_l',
  'image.tokenizer_g',
  'image.flux_t5_tokenizer',
  'image.flux_vae',
  'image.flux_clip_l',
  'image.flux_t5',
  'image.krea2_text_encoder',
  'image.krea2_tokenizer',
  'image.krea2_vae',
  'image.krea2_loras',
  'image.krea2_variant',
  'image.krea2_offload_text_encoder',
  'image.hidream_snap_2048',
  'image.output_dir',
  'image.motion_adapter',
  'image.wan_root',
  'image.weight_quant',
  'image.wy_rank',
  'image.text_encoder_quant',
  'image.exotic_attn',
  'image.exotic_attn_param',
  'image.amg_denoise',
  'image.wavelet_smooth',
  'image.deepcache',
  'image.tome_ratio',
  'image.gpu_backend',
  'image.temporal_cache_threshold',
  'image.temporal_cache_mode',
] as const;

type SettingKey = typeof SETTING_KEYS[number];

interface ImageSettings {
  'image.sd_generate_path'?: string;
  'image.checkpoint'?: string;
  'image.tokenizer_l'?: string;
  'image.tokenizer_g'?: string;
  'image.flux_t5_tokenizer'?: string;
  'image.flux_vae'?: string;
  'image.flux_clip_l'?: string;
  'image.flux_t5'?: string;
  'image.krea2_text_encoder'?: string;
  'image.krea2_tokenizer'?: string;
  'image.krea2_vae'?: string;
  'image.krea2_loras'?: string;
  'image.krea2_variant'?: string;
  'image.krea2_offload_text_encoder'?: string;
  'image.hidream_snap_2048'?: string;
  'image.output_dir'?: string;
  'image.motion_adapter'?: string;
  'image.wan_root'?: string;
  'image.weight_quant'?: string;
  'image.wy_rank'?: string;
  'image.text_encoder_quant'?: string;
  'image.exotic_attn'?: string;
  'image.exotic_attn_param'?: string;
  'image.amg_denoise'?: string;
  'image.wavelet_smooth'?: string;
  'image.deepcache'?: string;
  'image.tome_ratio'?: string;
  'image.gpu_backend'?: string;
  'image.temporal_cache_threshold'?: string;
  'image.temporal_cache_mode'?: string;
}

export default function ImagePanel({ onUseAsInput }: { onUseAsInput?: (img: StoredImage) => void } = {}) {
  const gen = useImageGen();
  const [showSettings, setShowSettings] = useState(false);
  const [settings, setSettings] = useState<ImageSettings>({});
  const [settingsLoaded, setSettingsLoaded] = useState(false);
  const [checkpointInfo, setCheckpointInfo] = useState<CheckpointInfo | null>(null);
  const [carouselIndex, setCarouselIndex] = useState<number | null>(null);
  // On mobile the sidebar is hidden by default; toggled via a button.
  const [showSidebar, setShowSidebar] = useState(false);

  const refreshCheckpointInfo = useCallback(async () => {
    try {
      setCheckpointInfo(await imageCheckpointInfo());
    } catch {
      setCheckpointInfo(null);
    }
  }, []);

  useEffect(() => {
    (async () => {
      const next: ImageSettings = {};
      for (const k of SETTING_KEYS) {
        const v = await settingsGet(k);
        if (v) next[k] = v;
      }
      setSettings(next);
      setSettingsLoaded(true);
      await refreshCheckpointInfo();
      // A checkpoint is the minimum. SD/SDXL also need a CLIP tokenizer, but
      // HiDream-O1 (a directory model) carries its own — so don't hard-require
      // tokenizer_l here; the backend errors clearly if an SD model lacks it.
      if (!next['image.checkpoint']) {
        setShowSettings(true);
      }
    })();
  }, [refreshCheckpointInfo]);

  const configured = !!settings['image.checkpoint'];
  // Wan is a separate model family with its own checkpoint: gating it on the
  // SD one would disable the whole composer for an install that has Wan set up
  // and nothing else.
  const wanConfigured = !!settings['image.wan_root'];

  const handleDelete = useCallback(async (id: number) => {
    await imageDelete(id, true);
    await gen.refreshGallery();
    // If the carousel was showing the deleted image, close it or shift.
    if (carouselIndex != null) {
      const newLen = gen.gallery.length - 1;
      if (newLen <= 0) setCarouselIndex(null);
      else if (carouselIndex >= newLen) setCarouselIndex(newLen - 1);
    }
  }, [gen, carouselIndex]);

  return (
    <div className="flex flex-1 min-h-0 relative">
      {/* Sidebar: gallery — hidden on mobile unless toggled */}
      <aside className={`${
        showSidebar ? 'absolute inset-0 z-30' : 'hidden'
      } sm:relative sm:flex sm:w-64 flex-col border-r border-gray-700 bg-gray-900`}>
        <div className="px-3 py-2 border-b border-gray-700 flex items-center justify-between">
          <span className="text-xs font-medium text-gray-200">Recent</span>
          <div className="flex gap-2">
            <button
              onClick={() => setShowSettings((s) => !s)}
              className={`text-[10px] px-1.5 py-0.5 rounded ${
                showSettings ? 'bg-gray-700 text-gray-100' : 'text-gray-400 hover:bg-gray-800'
              }`}
              title="Image engine settings"
            >
              ⚙
            </button>
            {/* Close sidebar on mobile */}
            <button
              onClick={() => setShowSidebar(false)}
              className="sm:hidden text-[10px] px-1.5 py-0.5 rounded text-gray-400 hover:bg-gray-800"
            >
              ✕
            </button>
          </div>
        </div>
        <div className="flex-1 overflow-y-auto">
          {gen.gallery.length === 0 && (
            <div className="px-3 py-6 text-xs text-gray-500">No images yet.</div>
          )}
          {gen.gallery.map((img, idx) => (
            <GalleryThumb
              key={img.id}
              image={img}
              onClick={() => { setCarouselIndex(idx); setShowSidebar(false); }}
              onDelete={() => handleDelete(img.id)}
            />
          ))}
        </div>
      </aside>

      {/* Center */}
      <section className="flex-1 flex flex-col min-w-0">
        {showSettings && settingsLoaded && (
          <SettingsBlock
            settings={settings}
            checkpointInfo={checkpointInfo}
            onSet={async (k, v) => {
              await settingsSet(k, v);
              setSettings((prev) => ({ ...prev, [k]: v }));
              await refreshCheckpointInfo();
            }}
            onSetMany={async (pairs) => {
              for (const [k, v] of pairs) {
                await settingsSet(k, v);
              }
              setSettings((prev) => {
                const next = { ...prev };
                for (const [k, v] of pairs) next[k] = v;
                return next;
              });
              await refreshCheckpointInfo();
            }}
            onClose={() => setShowSettings(false)}
          />
        )}
        {/* Mobile gallery toggle */}
        <div className="sm:hidden flex items-center border-b border-gray-700 px-3 py-1.5">
          <button
            onClick={() => setShowSidebar(true)}
            className="text-xs px-2 py-1 rounded bg-gray-800 hover:bg-gray-700 text-gray-300"
          >
            Gallery ({gen.gallery.length})
          </button>
          <button
            onClick={() => setShowSettings((s) => !s)}
            className="ml-auto text-[10px] px-1.5 py-0.5 rounded text-gray-400 hover:bg-gray-800"
          >
            ⚙ settings
          </button>
        </div>
        <Composer
          configured={configured}
          wanConfigured={wanConfigured}
          checkpointInfo={checkpointInfo}
          generating={gen.generating}
          onGenerate={gen.generate}
          onGenerateVideo={gen.generateVideo}
          onGenerateWanVideo={gen.generateWanVideo}
          onAbort={gen.abort}
          onResetAbort={gen.resetAbort}
        />
        <ResultArea
          progress={gen.progress}
          generating={gen.generating}
          lastError={gen.lastError}
          recentLogs={gen.recentLogs}
          gallery={gen.gallery}
          onImageClick={(idx) => setCarouselIndex(idx)}
        />
      </section>

      {/* Full-window carousel lightbox */}
      {carouselIndex != null && gen.gallery.length > 0 && (
        <Carousel
          gallery={gen.gallery}
          index={carouselIndex}
          onIndexChange={setCarouselIndex}
          onClose={() => setCarouselIndex(null)}
          onUseAsInput={onUseAsInput ? (img) => { setCarouselIndex(null); onUseAsInput(img); } : undefined}
        />
      )}
    </div>
  );
}

// ----------------------------------------------------------------------------

function formatCheckpointBadge(info: CheckpointInfo | null): string | null {
  if (!info || info.family === 'none') return null;
  if (info.format === 'missing') return 'checkpoint path not found';
  const parts: string[] = [];
  if (info.family === 'krea2') {
    const v = info.krea2_variant === 'turbo' ? 'Turbo' : info.krea2_variant === 'raw' ? 'Raw' : null;
    parts.push(v ? `Krea 2 ${v}` : 'Krea 2');
  } else if (info.family === 'flux') {
    parts.push('Flux');
  } else if (info.family === 'hidream') {
    parts.push('HiDream-O1');
  } else if (info.family === 'sdxl') {
    parts.push('SDXL');
  } else if (info.family === 'sd15') {
    parts.push('SD 1.5');
  } else {
    parts.push('Unknown checkpoint');
  }
  if (info.format === 'gguf') parts.push('GGUF');
  else if (info.has_scaled_fp8) parts.push('scaled FP8');
  else if (info.format && info.format !== 'none') parts.push(info.format);
  if (info.has_embedded_vae && info.has_embedded_text_encoder) {
    parts.push('bundled VAE + text encoder');
  } else if (info.has_embedded_vae) {
    parts.push('bundled VAE');
  } else if (info.has_embedded_text_encoder) {
    parts.push('bundled text encoder');
  }
  if (info.family === 'krea2' && info.lora_count > 0 && !info.lora_error) {
    parts.push(`${info.lora_count} LoRA${info.lora_count === 1 ? '' : 's'}`);
  }
  return parts.join(' · ');
}

function formatSize(mb: number): string {
  if (mb >= 1024) return `${(mb / 1024).toFixed(1)} GB`;
  if (mb > 0) return `${mb} MB`;
  return '<1 MB';
}

function slotPillStyle(state: string): string {
  switch (state) {
    case 'ok':
    case 'auto':
      return 'border-emerald-800 bg-emerald-950/50 text-emerald-200';
    case 'missing':
      return 'border-amber-700 bg-amber-950/50 text-amber-200';
    case 'invalid':
      return 'border-red-700 bg-red-950/60 text-red-200';
    default:
      return 'border-gray-700 bg-gray-800 text-gray-400';
  }
}

function slotPillIcon(state: string): string {
  switch (state) {
    case 'ok':
    case 'auto':
      return '✓ ';
    case 'missing':
      return '⚠ ';
    case 'invalid':
      return '✕ ';
    default:
      return '';
  }
}

function SettingsBlock({ settings, checkpointInfo, onSet, onSetMany, onClose }: {
  settings: ImageSettings;
  checkpointInfo: CheckpointInfo | null;
  onSet: (k: SettingKey, v: string) => Promise<void>;
  onSetMany: (pairs: [SettingKey, string][]) => Promise<void>;
  onClose: () => void;
}) {
  const native = isTauri();
  const badge = formatCheckpointBadge(checkpointInfo);
  const offloadOn = settings['image.krea2_offload_text_encoder'] === 'true';
  const hidreamSnap2048 = settings['image.hidream_snap_2048'] === 'true';

  const [scanResults, setScanResults] = useState<DiscoveredModelFile[] | null>(null);
  const [scanLabel, setScanLabel] = useState<string>('');
  const [scanBusy, setScanBusy] = useState(false);
  const [scanError, setScanError] = useState<string | null>(null);
  const [lanScanPath, setLanScanPath] = useState('');
  const [showLanScanInput, setShowLanScanInput] = useState(false);
  const [showOtherScan, setShowOtherScan] = useState(false);
  const [showVideoAdvanced, setShowVideoAdvanced] = useState(false);
  const [showExoticAccel, setShowExoticAccel] = useState(false);
  const [showAllRaw, setShowAllRaw] = useState(false);
  const [attnParamDraft, setAttnParamDraft] = useState(settings['image.exotic_attn_param'] || '');

  const waveletPresetSet = useMemo(() => new Set(['', '3:16:0:1.0:0.005', '3:16:0:1.0:0.01']), []);
  const normalizeWavelet = (raw?: string) => {
    const t = (raw || '').trim();
    return (t === '' || t === 'none' || t === 'off' || t === '0' || t === 'false') ? '' : t;
  };
  const waveletSmoothVal = normalizeWavelet(settings['image.wavelet_smooth']);
  const [waveletCustomMode, setWaveletCustomMode] = useState(
    () => waveletSmoothVal !== '' && !waveletPresetSet.has(waveletSmoothVal),
  );
  const [waveletCustomDraft, setWaveletCustomDraft] = useState(waveletSmoothVal);

  useEffect(() => {
    setAttnParamDraft(settings['image.exotic_attn_param'] || '');
  }, [settings['image.exotic_attn_param']]);

  useEffect(() => {
    const norm = normalizeWavelet(settings['image.wavelet_smooth']);
    setWaveletCustomDraft(norm);
    if (norm !== '' && !waveletPresetSet.has(norm)) {
      setWaveletCustomMode(true);
    }
  }, [settings['image.wavelet_smooth'], waveletPresetSet]);

  const weightQuantVal = settings['image.weight_quant'] || 'bf16';
  const wyRankVal = settings['image.wy_rank'] || '0';
  const textEncoderQuantVal = settings['image.text_encoder_quant'] || 'none';
  const exoticAttnVal = settings['image.exotic_attn'] || 'none';
  const amgDenoiseVal = settings['image.amg_denoise'] || 'none';
  const deepcacheVal = settings['image.deepcache'] || '0';
  const tomeRatioVal = settings['image.tome_ratio'] || '';
  const gpuBackendVal = settings['image.gpu_backend'] || 'auto';
  const temporalCacheThreshVal = settings['image.temporal_cache_threshold'] || '';
  const temporalCacheModeVal = settings['image.temporal_cache_mode'] || 'aaa';
  const hasExoticAccel =
    temporalCacheThreshVal !== ''
    || (weightQuantVal !== 'bf16' && weightQuantVal !== 'none')
    || (wyRankVal !== '0' && wyRankVal !== '')
    || (textEncoderQuantVal !== 'none' && textEncoderQuantVal !== '')
    || (exoticAttnVal !== 'none' && exoticAttnVal !== '')
    || (amgDenoiseVal !== 'none' && amgDenoiseVal !== '')
    || waveletSmoothVal !== ''
    || (deepcacheVal !== '0' && deepcacheVal !== '')
    || tomeRatioVal !== ''
    || (gpuBackendVal !== 'auto' && gpuBackendVal !== '');

  const missingCount = useMemo(
    () => (checkpointInfo?.slots ?? []).filter((s) => s.state === 'missing' || s.state === 'invalid').length,
    [checkpointInfo],
  );

  async function runFolderScan(dir: string) {
    setScanBusy(true);
    setScanError(null);
    try {
      const items = await imageScanFolder(dir);
      setScanResults(items);
      setScanLabel(dir);
      setShowLanScanInput(false);
    } catch (e) {
      setScanError(e instanceof Error ? e.message : String(e));
    } finally {
      setScanBusy(false);
    }
  }

  async function handleScanFolderClick() {
    if (native) {
      const { open } = await import('@tauri-apps/plugin-dialog');
      const picked = await open({ directory: true, multiple: false, title: 'Scan folder for models, VAEs, encoders, tokenizers & LoRAs' });
      if (typeof picked === 'string') await runFolderScan(picked);
    } else {
      setShowLanScanInput((v) => !v);
    }
  }

  async function handleIdentifyFilesClick() {
    if (!native) return;
    const { open } = await import('@tauri-apps/plugin-dialog');
    const picked = await open({ directory: false, multiple: true, title: 'Pick any model / VAE / encoder / tokenizer / LoRA files to identify' });
    const paths = typeof picked === 'string' ? [picked] : Array.isArray(picked) ? picked : [];
    if (paths.length === 0) return;
    setScanBusy(true);
    setScanError(null);
    try {
      const items = await imageClassifyPaths(paths);
      setScanResults(items);
      setScanLabel(`${paths.length} selected file${paths.length === 1 ? '' : 's'}`);
    } catch (e) {
      setScanError(e instanceof Error ? e.message : String(e));
    } finally {
      setScanBusy(false);
    }
  }

  async function applyDiscoveredItem(item: DiscoveredModelFile) {
    if (!item.setting_key) return;
    const key = item.setting_key as SettingKey;
    if (item.append) {
      const cur = (settings[key] || '').trim();
      const existing = cur.split(/[,;\n]/).map((s) => s.trim()).filter(Boolean);
      if (existing.some((e) => e === item.path || e.startsWith(`${item.path}:`))) return;
      const next = cur ? `${cur}, ${item.path}` : item.path;
      await onSet(key, next);
    } else {
      await onSet(key, item.path);
    }
  }

  async function autoFillFromScan(targetCheckpoint?: DiscoveredModelFile) {
    if (!scanResults) return;
    const pairs: [SettingKey, string][] = [];
    // Pick checkpoint if requested, or if none is configured yet.
    const checkpoints = scanResults.filter((f) => f.category === 'checkpoint' && f.setting_key === 'image.checkpoint');
    let family = targetCheckpoint?.family ?? checkpointInfo?.family ?? 'none';
    if (targetCheckpoint) {
      pairs.push(['image.checkpoint', targetCheckpoint.path]);
    } else if ((!settings['image.checkpoint'] || checkpointInfo?.format === 'missing') && checkpoints.length > 0) {
      const preferred = checkpoints.find((c) => c.family === 'krea2') ?? checkpoints[0];
      pairs.push(['image.checkpoint', preferred.path]);
      family = preferred.family;
    }

    // Fill matching companion slots that are currently missing/empty.
    const wantedKeysForFamily = (fam: string): SettingKey[] => {
      if (fam === 'krea2') return ['image.krea2_text_encoder', 'image.krea2_tokenizer', 'image.krea2_vae'];
      if (fam === 'flux') return ['image.tokenizer_l', 'image.flux_t5_tokenizer', 'image.flux_vae', 'image.flux_clip_l', 'image.flux_t5'];
      if (fam === 'sdxl') return ['image.tokenizer_l', 'image.tokenizer_g'];
      if (fam === 'sd15') return ['image.tokenizer_l'];
      return [];
    };
    const slotByKey = new Map<string, SlotStatus>((checkpointInfo?.slots ?? []).map((s) => [s.key, s]));
    for (const k of wantedKeysForFamily(family)) {
      const cur = settings[k]?.trim();
      const status = slotByKey.get(k);
      // Skip if already configured or auto-resolved (embedded / HF cache / beside)
      // unless switching to a brand-new checkpoint.
      if (!targetCheckpoint && (cur || status?.state === 'auto' || status?.state === 'ok')) continue;
      if (cur) continue;
      const match = scanResults.find((f) => f.setting_key === k);
      if (match) pairs.push([k, match.path]);
    }
    // Also pick up Wan 2.2 video dir if none is configured.
    if (!settings['image.wan_root']) {
      const wan = scanResults.find((f) => f.setting_key === 'image.wan_root');
      if (wan) pairs.push(['image.wan_root', wan.path]);
    }
    if (pairs.length > 0) {
      await onSetMany(pairs);
    }
  }

  const recognizedScan = useMemo(
    () => (scanResults ?? []).filter((f) => f.setting_key != null),
    [scanResults],
  );
  const unrecognizedScan = useMemo(
    () => (scanResults ?? []).filter((f) => f.setting_key == null),
    [scanResults],
  );
  const suggestionsByKey = useMemo(() => {
    const map = new Map<string, DiscoveredModelFile[]>();
    for (const f of recognizedScan) {
      if (!f.setting_key) continue;
      const list = map.get(f.setting_key) ?? [];
      list.push(f);
      map.set(f.setting_key, list);
    }
    return map;
  }, [recognizedScan]);

  return (
    <div className="border-b border-gray-700 bg-gray-900 px-4 py-3 space-y-3 max-h-[68vh] overflow-y-auto">
      {/* Header + Scan tools */}
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-sm font-medium text-gray-100">Model setup</span>
        {checkpointInfo && checkpointInfo.family !== 'none' && (
          <span className={`text-[11px] px-2 py-0.5 rounded border ${
            checkpointInfo.ready
              ? 'border-emerald-700 bg-emerald-950/50 text-emerald-200'
              : 'border-amber-700 bg-amber-950/50 text-amber-200'
          }`}>
            {checkpointInfo.ready
              ? '✓ Ready to generate'
              : checkpointInfo.format === 'missing'
                ? '✕ Checkpoint path not found'
                : checkpointInfo.family === 'unknown'
                  ? '✕ Unrecognized checkpoint'
                  : `⚠ ${missingCount} file${missingCount === 1 ? '' : 's'} still needed`}
          </span>
        )}
        <div className="ml-auto flex items-center gap-1.5">
          <button
            type="button"
            disabled={scanBusy}
            onClick={handleScanFolderClick}
            className="text-xs px-2.5 py-1 rounded bg-blue-700 hover:bg-blue-600 disabled:opacity-60 text-white"
            title="Inspect a messy folder (e.g. Downloads or models/) and auto-identify every model, VAE, text encoder, tokenizer & LoRA"
          >
            {scanBusy ? 'Scanning…' : 'Scan folder…'}
          </button>
          {native && (
            <button
              type="button"
              disabled={scanBusy}
              onClick={handleIdentifyFilesClick}
              className="text-xs px-2 py-1 rounded bg-gray-700 hover:bg-gray-600 disabled:opacity-60 text-gray-100"
              title="Pick any files you're unsure about — Klearu inspects their headers and tells you what each one is"
            >
              Identify files…
            </button>
          )}
          <button type="button" onClick={onClose} className="text-xs px-1.5 py-1 text-gray-400 hover:text-gray-200">
            close
          </button>
        </div>
      </div>

      {/* LAN browser fallback input for Scan folder */}
      {showLanScanInput && (
        <div className="flex items-center gap-2 bg-gray-800/70 border border-gray-700 rounded p-2">
          <input
            value={lanScanPath}
            onChange={(e) => setLanScanPath(e.target.value)}
            onKeyDown={(e) => { if (e.key === 'Enter' && lanScanPath.trim()) runFolderScan(lanScanPath.trim()); }}
            placeholder="Host folder path to scan (e.g. /Users/you/Downloads)"
            className="flex-1 bg-gray-900 border border-gray-700 rounded px-2 py-1 text-xs text-gray-100"
          />
          <button
            type="button"
            disabled={scanBusy || !lanScanPath.trim()}
            onClick={() => runFolderScan(lanScanPath.trim())}
            className="text-xs px-2.5 py-1 rounded bg-blue-700 hover:bg-blue-600 disabled:opacity-50 text-white"
          >
            Scan
          </button>
        </div>
      )}

      {scanError && (
        <div className="text-xs text-red-300 bg-red-950/40 border border-red-800 rounded px-2.5 py-1.5">
          Scan failed: {scanError}
        </div>
      )}

      {/* Scanner results card */}
      {scanResults && (
        <div className="border border-blue-800/70 bg-gray-950/70 rounded-lg p-3 space-y-2">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-medium text-blue-200">
              Found {recognizedScan.length} recognized file{recognizedScan.length === 1 ? '' : 's'} in{' '}
              <span className="text-gray-300 font-normal">{scanLabel}</span>
            </span>
            <div className="ml-auto flex items-center gap-1.5">
              {recognizedScan.length > 0 && (
                <button
                  type="button"
                  onClick={() => autoFillFromScan()}
                  className="text-xs px-2.5 py-1 rounded bg-emerald-700 hover:bg-emerald-600 text-white"
                >
                  Auto-fill matching files
                </button>
              )}
              <button
                type="button"
                onClick={() => setScanResults(null)}
                className="text-xs text-gray-400 hover:text-gray-200 px-1"
              >
                dismiss
              </button>
            </div>
          </div>

          {recognizedScan.length === 0 ? (
            <div className="text-xs text-gray-400">
              No recognized checkpoints, VAEs, text encoders, tokenizers, or Krea 2 LoRAs were found here.
            </div>
          ) : (
            <div className="space-y-1 max-h-52 overflow-y-auto pr-1">
              {recognizedScan.map((item) => {
                const isActive = item.setting_key != null && (
                  item.append
                    ? (settings[item.setting_key as SettingKey] || '').includes(item.path)
                    : settings[item.setting_key as SettingKey] === item.path
                );
                return (
                  <div
                    key={item.path}
                    className="flex items-center gap-2 bg-gray-900/90 border border-gray-800 rounded px-2.5 py-1.5"
                  >
                    <div className="min-w-0 flex-1">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="text-xs font-medium text-gray-100 truncate" title={item.path}>
                          {item.name}
                        </span>
                        <span className="text-[10px] px-1.5 py-0.5 rounded bg-gray-800 text-blue-200 border border-gray-700">
                          {item.label}
                        </span>
                        <span className="text-[10px] text-gray-500">{formatSize(item.size_mb)}</span>
                      </div>
                      <div className="text-[11px] text-gray-400 truncate">{item.detail}</div>
                    </div>
                    {item.category === 'checkpoint' ? (
                      <button
                        type="button"
                        onClick={() => autoFillFromScan(item)}
                        className={`text-xs px-2 py-1 rounded shrink-0 ${
                          isActive
                            ? 'bg-emerald-900/60 text-emerald-200 border border-emerald-700'
                            : 'bg-blue-700 hover:bg-blue-600 text-white'
                        }`}
                      >
                        {isActive ? '✓ Active' : 'Use model'}
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={() => applyDiscoveredItem(item)}
                        className={`text-xs px-2 py-1 rounded shrink-0 ${
                          isActive
                            ? 'bg-emerald-900/60 text-emerald-200 border border-emerald-700'
                            : 'bg-gray-700 hover:bg-gray-600 text-gray-100'
                        }`}
                      >
                        {isActive ? '✓ Added' : item.append ? '+ Add LoRA' : 'Assign'}
                      </button>
                    )}
                  </div>
                );
              })}
            </div>
          )}

          {unrecognizedScan.length > 0 && (
            <div className="pt-1 border-t border-gray-800">
              <button
                type="button"
                onClick={() => setShowOtherScan((v) => !v)}
                className="text-[11px] text-gray-400 hover:text-gray-200"
              >
                {showOtherScan ? '▾' : '▸'} {unrecognizedScan.length} other weight file{unrecognizedScan.length === 1 ? '' : 's'} skipped
              </button>
              {showOtherScan && (
                <div className="mt-1 space-y-1 max-h-32 overflow-y-auto">
                  {unrecognizedScan.map((item) => (
                    <div key={item.path} className="text-[11px] text-gray-400 flex items-center gap-2 px-1">
                      <span className="text-gray-300 truncate">{item.name}</span>
                      <span className="text-gray-500">· {item.label} — {item.detail}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* Step 1: Main model checkpoint */}
      <div className="border border-gray-800 bg-gray-950/50 rounded-lg p-3 space-y-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-gray-200">1. Image model (checkpoint)</span>
          {badge && (
            <span className={`text-[11px] px-2 py-0.5 rounded border ${
              checkpointInfo?.format === 'missing' || checkpointInfo?.family === 'unknown'
                ? 'border-red-700 bg-red-950/60 text-red-200'
                : checkpointInfo?.family === 'krea2'
                  ? 'border-emerald-700 bg-emerald-950/50 text-emerald-200'
                  : 'border-gray-700 bg-gray-800 text-gray-200'
            }`}>
              {badge}
            </span>
          )}
        </div>
        <div className="text-[11px] text-gray-400">
          Pick a <code className="text-gray-300">.safetensors</code> file, <code className="text-gray-300">.gguf</code> file, or Diffusers folder. Klearu detects the architecture automatically and only shows the extra files it needs below.
        </div>
        <SettingField
          label="Checkpoint"
          placeholder="Krea 2, Flux, HiDream-O1, SDXL, or SD 1.5 file or folder"
          k="image.checkpoint"
          value={settings['image.checkpoint']}
          onSet={onSet}
          pickFile
          pickDir
          compactLabel
        />
      </div>

      {/* Step 2: Only the companion files THIS model needs */}
      {checkpointInfo && checkpointInfo.family === 'hidream' && (
        <div className="border border-emerald-900/70 bg-emerald-950/20 rounded-lg px-3 py-2 space-y-2 text-xs text-emerald-200">
          <div>✓ HiDream-O1 is self-contained — no companion VAE, text encoder, or tokenizer files needed.</div>
          <label className="flex items-center gap-2 text-gray-200 cursor-pointer pt-1 border-t border-emerald-900/50">
            <input
              type="checkbox"
              checked={hidreamSnap2048}
              onChange={(e) => onSet('image.hidream_snap_2048', e.target.checked ? 'true' : '')}
              className="rounded border-gray-700 bg-gray-800"
            />
            <span>Snap to HiDream-O1 native 2048² resolution (~4× slower, sharper detail)</span>
          </label>
        </div>
      )}

      {checkpointInfo && checkpointInfo.slots.length > 0 && (
        <div className="border border-gray-800 bg-gray-950/50 rounded-lg p-3 space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-medium text-gray-200">
              2. Files for {checkpointInfo.family === 'krea2' ? 'Krea 2'
                : checkpointInfo.family === 'flux' ? 'Flux'
                : checkpointInfo.family === 'sdxl' ? 'SDXL'
                : 'SD 1.5'}
            </span>
            <span className="text-[11px] text-gray-500">
              Slots marked ✓ auto-found or embedded can stay blank
            </span>
          </div>

          <div className="space-y-2.5">
            {checkpointInfo.slots.map((slot) => {
              const key = slot.key as SettingKey;
              const suggestions = suggestionsByKey.get(slot.key) ?? [];
              return (
                <div key={slot.key} className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-xs font-medium text-gray-200">{slot.label}</span>
                    <span className={`text-[10px] px-1.5 py-0.5 rounded border ${slotPillStyle(slot.state)}`}>
                      {slotPillIcon(slot.state)}{slot.status_text}
                    </span>
                  </div>
                  <div className="text-[11px] text-gray-400">{slot.why}</div>
                  <SettingField
                    label=""
                    placeholder={slot.placeholder}
                    k={key}
                    value={settings[key]}
                    onSet={onSet}
                    pickFile={slot.accepts_file}
                    pickDir={slot.accepts_dir}
                    appendFile={slot.append}
                  />
                  {suggestions.length > 0 && (slot.state === 'missing' || slot.append) && (
                    <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                      <span className="text-[10px] text-gray-500">From scan:</span>
                      {suggestions.slice(0, 4).map((s) => (
                        <button
                          key={s.path}
                          type="button"
                          onClick={() => applyDiscoveredItem(s)}
                          className="text-[11px] px-2 py-0.5 rounded bg-blue-950/60 hover:bg-blue-900/70 border border-blue-800 text-blue-200"
                          title={s.path}
                        >
                          {slot.append ? `+ ${s.name}` : `Use ${s.name}`}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          {checkpointInfo.family === 'krea2' && (
            <div className="pt-2 border-t border-gray-800 space-y-2">
              <div className="flex items-center gap-2">
                <label htmlFor="krea2-variant" className="text-xs text-gray-300 w-36 shrink-0">Krea 2 variant</label>
                <select
                  id="krea2-variant"
                  value={settings['image.krea2_variant'] || 'auto'}
                  onChange={(e) => onSet('image.krea2_variant', e.target.value)}
                  className="flex-1 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-xs text-gray-100"
                >
                  <option value="auto">Auto-detect</option>
                  <option value="turbo">Turbo (distilled, 8 steps, no CFG)</option>
                  <option value="raw">Raw (base, CFG 4.5–5.5)</option>
                </select>
              </div>
              <label className="flex items-center gap-2 text-xs text-gray-300 cursor-pointer">
                <input
                  type="checkbox"
                  checked={offloadOn}
                  onChange={(e) => onSet('image.krea2_offload_text_encoder', e.target.checked ? 'true' : '')}
                  className="rounded border-gray-700 bg-gray-800"
                />
                <span>Offload Qwen3-VL text encoder between prompts (~7 GB less peak RAM)</span>
              </label>
            </div>
          )}
        </div>
      )}

      {(!checkpointInfo || checkpointInfo.family === 'none') && !scanResults && (
        <div className="border border-dashed border-gray-700 rounded-lg px-3 py-3 text-xs text-gray-400">
          Have a disorganized folder of downloaded checkpoints, VAEs, text encoders, tokenizers, or LoRAs?
          Click <strong className="text-gray-200">Scan folder…</strong> above and Klearu will identify every file and put each one in the right slot.
        </div>
      )}

      {/* Collapsible Video, Output, Exotic LA & Advanced */}
      <div className="border-t border-gray-800 pt-2 space-y-2">
        <div className="flex flex-wrap items-center gap-4">
          <button
            type="button"
            onClick={() => setShowVideoAdvanced((v) => !v)}
            className="text-xs text-gray-400 hover:text-gray-200"
          >
            {showVideoAdvanced ? '▾' : '▸'} Video, output &amp; advanced
          </button>
          <button
            type="button"
            onClick={() => setShowExoticAccel((v) => !v)}
            className="text-xs text-gray-400 hover:text-gray-200 flex items-center gap-1.5"
          >
            <span>{showExoticAccel ? '▾' : '▸'} Exotic linear algebra &amp; acceleration</span>
            {hasExoticAccel && (
              <span className="inline-block w-1.5 h-1.5 rounded-full bg-emerald-400" title="Acceleration enabled" />
            )}
          </button>
          <button
            type="button"
            onClick={() => setShowAllRaw((v) => !v)}
            className="text-xs text-gray-500 hover:text-gray-300 ml-auto"
          >
            {showAllRaw ? 'Hide all raw fields' : 'Show all raw fields'}
          </button>
        </div>

        {showVideoAdvanced && (
          <div className="space-y-2 pl-2 border-l border-gray-800">
            <SettingField label="Wan 2.2 video dir" k="image.wan_root" value={settings['image.wan_root']} onSet={onSet} pickDir
              placeholder="directory holding transformer/, vae/, text_encoder/, tokenizer/" />
            <SettingField label="AnimateDiff adapter" k="image.motion_adapter" value={settings['image.motion_adapter']} onSet={onSet} pickFile
              placeholder="mm_sdxl_v10_beta.safetensors (SD/SDXL video mode)" />
            <SettingField label="Output dir" k="image.output_dir" value={settings['image.output_dir']} onSet={onSet} pickDir
              placeholder="default — ~/.klearu/images/" />
            <SettingField label="sd_generate binary" k="image.sd_generate_path" value={settings['image.sd_generate_path']} onSet={onSet} pickFile
              placeholder="auto-detect — legacy CLI fallback" />
          </div>
        )}

        {showExoticAccel && (
          <div className="space-y-2 pl-2 border-l border-gray-800">
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              <div className="flex items-center gap-2">
                <label className="text-xs text-gray-300 w-36 shrink-0">Temporal step cache</label>
                <select
                  value={temporalCacheThreshVal}
                  onChange={(e) => onSet('image.temporal_cache_threshold', e.target.value)}
                  className="flex-1 min-w-0 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-xs text-gray-100"
                  title="Accelerates HiDream, Flux, and Krea 2 denoising steps without reloading weights"
                >
                  <option value="">Off (exact)</option>
                  <option value="0.15">Conservative (0.15, ~1.6×)</option>
                  <option value="0.25">Fast (0.25, ~2.2×)</option>
                  <option value="0.35">Aggressive (0.35, ~2.8×)</option>
                </select>
              </div>
              {temporalCacheThreshVal !== '' && (
                <div className="flex items-center gap-2">
                  <label className="text-xs text-gray-300 w-36 shrink-0">Cache extrapolator</label>
                  <select
                    value={temporalCacheModeVal}
                    onChange={(e) => onSet('image.temporal_cache_mode', e.target.value)}
                    className="flex-1 min-w-0 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-xs text-gray-100"
                  >
                    <option value="aaa">AAA Rational (recommended)</option>
                    <option value="loewner">Loewner Rational</option>
                    <option value="taylor">TaylorSeer (2nd-order poly)</option>
                  </select>
                </div>
              )}
              <div className="flex items-center gap-2">
                <label className="text-xs text-gray-300 w-36 shrink-0">GPU backend</label>
                <select
                  value={gpuBackendVal}
                  onChange={(e) => onSet('image.gpu_backend', e.target.value)}
                  className="flex-1 min-w-0 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-xs text-gray-100"
                >
                  <option value="auto">Auto</option>
                  <option value="metal">Metal (Apple)</option>
                  <option value="cuda">CUDA (NVIDIA)</option>
                  <option value="hip">HIP (AMD ROCm)</option>
                  <option value="cpu">CPU</option>
                </select>
              </div>
              <div className="flex items-center gap-2">
                <label className="text-xs text-gray-300 w-36 shrink-0">Weight quantization</label>
                <select
                  value={weightQuantVal}
                  onChange={(e) => onSet('image.weight_quant', e.target.value)}
                  className="flex-1 min-w-0 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-xs text-gray-100"
                >
                  <option value="bf16">BF16 (Full)</option>
                  <option value="leech2.5">Leech Λ24 2.5-bit</option>
                  <option value="leech1.5">Leech Λ24 1.5-bit</option>
                  <option value="svdleech2.5">SVD+Leech 2.5-bit</option>
                  <option value="svdleech1.5">SVD+Leech 1.5-bit</option>
                  <option value="svdq4">SVDQuant Q4</option>
                  <option value="e8">E8 3-bit</option>
                  <option value="svde8">SVD+E8</option>
                  <option value="q8">Q8_0</option>
                  <option value="q4">Q4_0</option>
                </select>
              </div>
              <div className="flex items-center gap-2">
                <label className="text-xs text-gray-300 w-36 shrink-0">Compact WY rank</label>
                <select
                  value={wyRankVal}
                  onChange={(e) => onSet('image.wy_rank', e.target.value)}
                  className="flex-1 min-w-0 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-xs text-gray-100"
                >
                  <option value="0">Off</option>
                  <option value="8">8</option>
                  <option value="16">16</option>
                  <option value="32">32</option>
                </select>
              </div>
              <div className="flex items-center gap-2">
                <label className="text-xs text-gray-300 w-36 shrink-0">Text encoder quant</label>
                <select
                  value={textEncoderQuantVal}
                  onChange={(e) => onSet('image.text_encoder_quant', e.target.value)}
                  className="flex-1 min-w-0 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-xs text-gray-100"
                >
                  <option value="none">None</option>
                  <option value="leech2.5">Leech 2.5-bit</option>
                  <option value="leech1.5">Leech 1.5-bit</option>
                  <option value="e8-3">E8 3-bit</option>
                  <option value="e8-2">E8 2-bit</option>
                </select>
              </div>
              <div className="flex items-center gap-2">
                <label className="text-xs text-gray-300 w-36 shrink-0">Attention accel</label>
                <select
                  value={exoticAttnVal}
                  onChange={(e) => onSet('image.exotic_attn', e.target.value)}
                  className="flex-1 min-w-0 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-xs text-gray-100"
                >
                  <option value="none">Standard Flash/Dense</option>
                  <option value="maxvol">MaxVol / ACA Nonlinear</option>
                  <option value="fmm">Multi-Level FMM</option>
                  <option value="hss">HSS Hierarchical</option>
                </select>
              </div>
              {exoticAttnVal !== 'none' && (
                <div className="flex items-center gap-2">
                  <label className="text-xs text-gray-300 w-36 shrink-0">
                    {exoticAttnVal === 'maxvol' ? 'MaxVol rank' : exoticAttnVal === 'fmm' ? 'FMM leaf size' : 'HSS tile size'}
                  </label>
                  <input
                    type="number"
                    min={0}
                    value={attnParamDraft}
                    placeholder={exoticAttnVal === 'maxvol' ? 'auto (32)' : exoticAttnVal === 'fmm' ? 'auto (4)' : 'auto'}
                    onChange={(e) => setAttnParamDraft(e.target.value)}
                    onBlur={() => {
                      const trimmed = attnParamDraft.trim();
                      if (trimmed !== (settings['image.exotic_attn_param'] || '')) {
                        onSet('image.exotic_attn_param', trimmed);
                      }
                    }}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') {
                        e.preventDefault();
                        onSet('image.exotic_attn_param', attnParamDraft.trim());
                      }
                    }}
                    className="flex-1 min-w-0 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-xs text-gray-100"
                  />
                </div>
              )}
              <div className="flex items-center gap-2">
                <label className="text-xs text-gray-300 w-36 shrink-0">AMG V-Cycle denoiser</label>
                <select
                  value={amgDenoiseVal}
                  onChange={(e) => onSet('image.amg_denoise', e.target.value)}
                  className="flex-1 min-w-0 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-xs text-gray-100"
                >
                  <option value="none">Off</option>
                  <option value="2:0.10">2 levels (0.10)</option>
                  <option value="3:0.15">3 levels (0.15)</option>
                  <option value="4:0.20">4 levels (0.20)</option>
                </select>
              </div>
              <div className="flex items-center gap-2">
                <label
                  className="text-xs text-gray-300 w-36 shrink-0"
                  title="System S Chebyshev band-selective wavelet shrinkage: stabilizes DeepCache and low-band noise while preserving high-frequency texture unlike raw AMG smoothing"
                >
                  Wavelet shrinkage (S)
                </label>
                <select
                  value={waveletCustomMode ? '__custom__' : (waveletPresetSet.has(waveletSmoothVal) ? waveletSmoothVal : '__custom__')}
                  onChange={(e) => {
                    const v = e.target.value;
                    if (v === '__custom__') {
                      setWaveletCustomMode(true);
                    } else {
                      setWaveletCustomMode(false);
                      onSet('image.wavelet_smooth', v);
                    }
                  }}
                  title="Recommended: Gentle Shrinkage (3:16:0:1.0:0.005) stabilizes DeepCache while preserving high-frequency texture unlike raw AMG smoothing"
                  className="flex-1 min-w-0 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-xs text-gray-100"
                >
                  <option value="">Off</option>
                  <option value="3:16:0:1.0:0.005">Gentle Shrinkage — DeepCache Stabilizer (3:16:0:1.0:0.005)</option>
                  <option value="3:16:0:1.0:0.01">Medium Shrinkage (3:16:0:1.0:0.01)</option>
                  <option value="__custom__">Custom…</option>
                </select>
              </div>
              {waveletCustomMode && (
                <div className="flex items-center gap-2">
                  <label className="text-xs text-gray-300 w-36 shrink-0">Wavelet spec</label>
                  <input
                    value={waveletCustomDraft}
                    placeholder="<scales:order:cutoff:gain[:tau[:end_frac]]>"
                    title="Format: scales:order:cutoff:gain[:tau[:end_frac]] (e.g. 3:16:0:1.0:0.005)"
                    onChange={(e) => setWaveletCustomDraft(e.target.value)}
                    onBlur={() => {
                      const trimmed = waveletCustomDraft.trim();
                      if (trimmed !== (settings['image.wavelet_smooth'] || '').trim()) {
                        onSet('image.wavelet_smooth', trimmed);
                      }
                    }}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') {
                        e.preventDefault();
                        onSet('image.wavelet_smooth', waveletCustomDraft.trim());
                      }
                    }}
                    className="flex-1 min-w-0 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-xs text-gray-100"
                  />
                </div>
              )}
              <div className="flex items-center gap-2">
                <label className="text-xs text-gray-300 w-36 shrink-0">SD DeepCache</label>
                <select
                  value={deepcacheVal}
                  onChange={(e) => onSet('image.deepcache', e.target.value)}
                  className="flex-1 min-w-0 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-xs text-gray-100"
                >
                  <option value="0">Off</option>
                  <option value="2">Every 2</option>
                  <option value="3">Every 3</option>
                </select>
              </div>
              <div className="flex items-center gap-2">
                <label className="text-xs text-gray-300 w-36 shrink-0">ToMe merge ratio</label>
                <select
                  value={tomeRatioVal}
                  onChange={(e) => onSet('image.tome_ratio', e.target.value)}
                  className="flex-1 min-w-0 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-xs text-gray-100"
                >
                  <option value="">Off</option>
                  <option value="0.25">0.25</option>
                  <option value="0.50">0.50</option>
                </select>
              </div>
            </div>
            <div className="text-[11px] text-gray-500">
              GPU backend, weight, WY, and text-encoder quantization reload cached weights on next generate; temporal step cache (HiDream/Flux/Krea 2), attention, AMG, System S wavelet shrinkage, DeepCache, and ToMe apply immediately.
            </div>
          </div>
        )}

        {showAllRaw && (
          <div className="space-y-1.5 pl-2 border-l border-gray-800 pt-1">
            <div className="text-[11px] text-gray-500 mb-1">All model companion paths (manual override):</div>
            <SettingField label="CLIP-L tokenizer.json"        k="image.tokenizer_l"        value={settings['image.tokenizer_l']}        onSet={onSet} pickFile />
            <SettingField label="CLIP-G tokenizer.json (SDXL)" k="image.tokenizer_g"        value={settings['image.tokenizer_g']}        onSet={onSet} pickFile />
            <SettingField label="T5 tokenizer.json (Flux)"     k="image.flux_t5_tokenizer"  value={settings['image.flux_t5_tokenizer']}  onSet={onSet} pickFile />
            <SettingField label="Flux VAE (ae.safetensors)"    k="image.flux_vae"           value={settings['image.flux_vae']}           onSet={onSet} pickFile />
            <SettingField label="Flux CLIP-L (.safetensors)"   k="image.flux_clip_l"        value={settings['image.flux_clip_l']}        onSet={onSet} pickFile />
            <SettingField label="Flux T5-XXL (.safetensors)"   k="image.flux_t5"            value={settings['image.flux_t5']}            onSet={onSet} pickFile />
            <SettingField label="Krea 2 text encoder"          k="image.krea2_text_encoder" value={settings['image.krea2_text_encoder']} onSet={onSet} pickFile pickDir />
            <SettingField label="Krea 2 tokenizer.json"        k="image.krea2_tokenizer"    value={settings['image.krea2_tokenizer']}    onSet={onSet} pickFile />
            <SettingField label="Krea 2 VAE"                   k="image.krea2_vae"          value={settings['image.krea2_vae']}          onSet={onSet} pickFile pickDir />
            <SettingField label="Krea 2 LoRAs"                 k="image.krea2_loras"        value={settings['image.krea2_loras']}        onSet={onSet} appendFile />
          </div>
        )}
      </div>
    </div>
  );
}

function SettingField({ label, placeholder, k, value, onSet, pickFile, pickDir, appendFile, compactLabel }: {
  label: string;
  placeholder?: string;
  k: SettingKey;
  value?: string;
  onSet: (k: SettingKey, v: string) => Promise<void>;
  pickFile?: boolean;
  pickDir?: boolean;
  appendFile?: boolean;
  compactLabel?: boolean;
}) {
  const [draft, setDraft] = useState(value || '');
  const native = isTauri();
  useEffect(() => { setDraft(value || ''); }, [value]);
  async function commit(next: string) {
    setDraft(next);
    if (next !== (value || '')) await onSet(k, next);
  }
  async function pick(directory: boolean, append = false) {
    if (!native) return;
    const { open } = await import('@tauri-apps/plugin-dialog');
    const picked = await open({ directory, multiple: append, title: label || k });
    const items = typeof picked === 'string' ? [picked] : Array.isArray(picked) ? picked : [];
    if (items.length > 0) {
      const next = append && draft.trim()
        ? `${draft.trim()}, ${items.join(', ')}`
        : items.join(', ');
      setDraft(next);
      await onSet(k, next);
    }
  }
  return (
    <div className="flex items-center gap-2">
      {label && (
        <label className={`text-xs text-gray-300 shrink-0 ${compactLabel ? 'w-24' : 'w-40'}`}>{label}</label>
      )}
      <input
        value={draft}
        placeholder={placeholder}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={() => { commit(draft); }}
        onKeyDown={(e) => { if (e.key === 'Enter') { e.preventDefault(); commit(draft); } }}
        className="flex-1 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-xs text-gray-100 min-w-0"
      />
      {draft && (
        <button
          type="button"
          onClick={() => commit('')}
          title="clear"
          className="text-xs px-1.5 py-1 rounded bg-gray-800 hover:bg-gray-700 text-gray-400 hover:text-gray-200"
        >
          ×
        </button>
      )}
      {native && pickFile && (
        <button type="button" onClick={() => pick(false)} className="text-xs px-2 py-1 rounded bg-gray-700 hover:bg-gray-600 text-gray-100">
          file…
        </button>
      )}
      {native && appendFile && (
        <button type="button" onClick={() => pick(false, true)} className="text-xs px-2 py-1 rounded bg-gray-700 hover:bg-gray-600 text-gray-100">
          + file…
        </button>
      )}
      {native && pickDir && (
        <button type="button" onClick={() => pick(true)} className="text-xs px-2 py-1 rounded bg-gray-700 hover:bg-gray-600 text-gray-100">
          dir…
        </button>
      )}
    </div>
  );
}

// ----------------------------------------------------------------------------

function useSessionState<T>(key: string, initial: T): [T, (v: T) => void] {
  const [val, setVal] = useState<T>(() => {
    try {
      const stored = sessionStorage.getItem(key);
      return stored != null ? JSON.parse(stored) : initial;
    } catch { return initial; }
  });
  const set = useCallback((v: T) => {
    setVal(v);
    try { sessionStorage.setItem(key, JSON.stringify(v)); } catch {}
  }, [key]);
  return [val, set];
}

function Composer({ configured, wanConfigured, checkpointInfo, generating, onGenerate, onGenerateVideo, onGenerateWanVideo, onAbort, onResetAbort }: {
  configured: boolean;
  wanConfigured: boolean;
  checkpointInfo: CheckpointInfo | null;
  generating: boolean;
  onGenerate: (req: import('../lib/tauri').GenerateRequest) => Promise<boolean>;
  onGenerateVideo: (req: VideoGenerateRequest) => Promise<void>;
  onGenerateWanVideo: (req: WanVideoGenerateRequest) => Promise<void>;
  onAbort: () => Promise<void>;
  onResetAbort: () => void;
}) {
  const [prompt, setPrompt] = useSessionState('img_prompt', '');
  const [neg, setNeg] = useSessionState('img_neg', '');
  const [steps, setSteps] = useSessionState<number>('img_steps', 28);
  const [cfg, setCfg] = useSessionState<number>('img_cfg', 7.5);
  const [seed, setSeed] = useSessionState<string>('img_seed', '');
  const [batch, setBatch] = useSessionState<number>('img_batch', 1);
  const [mode, setMode] = useSessionState<'image' | 'video'>('img_mode', 'image');
  const [numFrames, setNumFrames] = useSessionState<number>('img_frames', 16);
  const [fps, setFps] = useSessionState<number>('img_fps', 8);
  // Which video model. Wan is a separate family with its own checkpoint, its
  // own native resolution, and start/end frame conditioning.
  // Default to whichever backend is actually configured. AnimateDiff needs the
  // SD checkpoint, so defaulting to it on a Wan-only install leaves the prompt
  // locked with a message about a model the user never intended to use.
  const [videoBackend, setVideoBackend] = useSessionState<'animatediff' | 'wan'>(
    'img_video_backend', wanConfigured && !configured ? 'wan' : 'animatediff');
  // Wan's reference settings. It degrades sharply below its native size, so
  // these default to what it was trained on rather than to something small.
  const [wanWidth, setWanWidth] = useSessionState<number>('img_wan_w', 1280);
  const [wanHeight, setWanHeight] = useSessionState<number>('img_wan_h', 704);
  // Wan keeps its own steps/cfg/frames/fps rather than sharing the SD ones.
  // The shared defaults are AnimateDiff's — 28 steps, cfg 7.5, 16 frames at
  // 8 fps — and every one of those is wrong here: Wan's reference is guidance
  // 5.0 at 24 fps, and 16 frames at 8 fps is half a second of slow-motion.
  // Separate keys also mean switching backends does not clobber the other's.
  const [wanSteps, setWanSteps] = useSessionState<number>('img_wan_steps', 30);
  const [wanCfg, setWanCfg] = useSessionState<number>('img_wan_cfg', 5.0);
  const [wanFrames, setWanFrames] = useSessionState<number>('img_wan_frames', 49);
  const [wanFps, setWanFps] = useSessionState<number>('img_wan_fps', 24);
  // Start/end conditioning frames. Bytes + an object URL, exactly like
  // refImages — never a filesystem path, so incognito needs no special case.
  const [startFrame, setStartFrame] = useState<{ bytes: Uint8Array; url: string } | null>(null);
  const [endFrame, setEndFrame] = useState<{ bytes: Uint8Array; url: string } | null>(null);
  const startInputRef = useRef<HTMLInputElement | null>(null);
  const endInputRef = useRef<HTMLInputElement | null>(null);
  // Output size for the models that take one (Krea 2, Flux, HiDream). SD/SDXL
  // keep their checkpoint's native size. Krea 2 Turbo is trained for
  // 1024–2048; 2048² costs roughly 6x the time of 1024².
  const [imgWidth, setImgWidth] = useSessionState<number>('img_w', 1024);
  const [imgHeight, setImgHeight] = useSessionState<number>('img_h', 1024);
  const [sampler, setSampler] = useSessionState<string>('img_sampler', 'ddim');
  const [karras, setKarras] = useSessionState<boolean>('img_karras', false);
  // Reference images for HiDream-O1 reference editing. Held in memory only
  // (Uint8Array bytes + a preview object URL); never persisted — so this works
  // in incognito with no filesystem round-trip.
  const [refImages, setRefImages] = useState<{ bytes: Uint8Array; url: string }[]>([]);
  const refInputRef = useRef<HTMLInputElement | null>(null);

  async function addRefImages(files: FileList | null) {
    if (!files) return;
    const added: { bytes: Uint8Array; url: string }[] = [];
    for (const file of Array.from(files)) {
      const buf = new Uint8Array(await file.arrayBuffer());
      added.push({ bytes: buf, url: URL.createObjectURL(new Blob([buf], { type: file.type || 'image/png' })) });
    }
    setRefImages((prev) => [...prev, ...added]);
  }

  function removeRefImage(idx: number) {
    setRefImages((prev) => {
      const next = prev.slice();
      const [gone] = next.splice(idx, 1);
      if (gone) URL.revokeObjectURL(gone.url);
      return next;
    });
  }

  // What this composer actually needs configured, which depends on the
  // backend selected — not always the SD checkpoint.
  const usingWan = mode === 'video' && videoBackend === 'wan';
  const ready = usingWan ? wanConfigured : configured;

  async function pickFrame(
    files: FileList | null,
    set: (v: { bytes: Uint8Array; url: string } | null) => void,
    prev: { bytes: Uint8Array; url: string } | null,
  ) {
    const file = files?.[0];
    if (!file) return;
    const bytes = new Uint8Array(await file.arrayBuffer());
    if (prev) URL.revokeObjectURL(prev.url);
    set({ bytes, url: URL.createObjectURL(new Blob([bytes], { type: file.type || 'image/png' })) });
  }

  function clearFrame(
    set: (v: null) => void,
    prev: { bytes: Uint8Array; url: string } | null,
  ) {
    if (prev) URL.revokeObjectURL(prev.url);
    set(null);
  }

  // Release preview object URLs on unmount.
  useEffect(() => () => {
    refImages.forEach((r) => URL.revokeObjectURL(r.url));
    if (startFrame) URL.revokeObjectURL(startFrame.url);
    if (endFrame) URL.revokeObjectURL(endFrame.url);
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  async function submit() {
    if (!prompt.trim() || generating) return;
    const baseSeed = seed.trim() ? Number(seed) : undefined;
    if (mode === 'video' && videoBackend === 'wan') {
      await onGenerateWanVideo({
        prompt,
        negative_prompt: neg.trim() || undefined,
        steps: wanSteps,
        guidance_scale: wanCfg,
        seed: baseSeed,
        num_frames: wanFrames,
        width: wanWidth,
        height: wanHeight,
        fps: wanFps,
        start_image_b64: startFrame ? toBase64(startFrame.bytes) : undefined,
        end_image_b64: endFrame ? toBase64(endFrame.bytes) : undefined,
      });
    } else if (mode === 'video') {
      await onGenerateVideo({
        prompt,
        negative_prompt: neg.trim() || undefined,
        steps,
        cfg_scale: cfg,
        seed: baseSeed,
        num_frames: numFrames,
        fps,
      });
    } else {
      const count = Math.max(1, Math.min(batch, 100));
      const refs = refImages.length ? refImages.map((r) => r.bytes) : undefined;
      onResetAbort(); // clear any prior abort before starting this batch
      for (let i = 0; i < count; i++) {
        const ok = await onGenerate({
          prompt,
          negative_prompt: neg.trim() || undefined,
          steps,
          cfg_scale: cfg,
          seed: baseSeed != null ? baseSeed + i : undefined,
          ref_image_bytes: refs,
          sampler,
          karras,
          width: imgWidth,
          height: imgHeight,
        });
        if (!ok) break; // user aborted — stop the whole batch
      }
    }
  }

  return (
    <div className="border-b border-gray-700 px-4 py-3 space-y-2">
      {/* Image / Video mode toggle + detected checkpoint badge */}
      <div className="flex flex-wrap items-center gap-2">
        <div className="flex bg-gray-800 rounded-lg p-0.5 w-fit">
          <button
            onClick={() => setMode('image')}
            className={`px-3 py-0.5 rounded-md text-xs font-medium ${
              mode === 'image' ? 'bg-gray-600 text-gray-100' : 'text-gray-400'
            }`}
          >Image</button>
          <button
            onClick={() => setMode('video')}
            className={`px-3 py-0.5 rounded-md text-xs font-medium ${
              mode === 'video' ? 'bg-purple-700 text-purple-50' : 'text-gray-400'
            }`}
          >Video</button>
        </div>
        {mode === 'image' && checkpointInfo?.family === 'krea2' && (
          <span className="text-[11px] px-2 py-0.5 rounded bg-emerald-950/50 border border-emerald-800 text-emerald-200">
            {formatCheckpointBadge(checkpointInfo)}
          </span>
        )}
        {mode === 'image' && checkpointInfo?.lora_error && (
          <span className="text-[11px] text-red-300">{checkpointInfo.lora_error}</span>
        )}
      </div>
      <textarea
        value={prompt}
        onChange={(e) => setPrompt(e.target.value)}
        onKeyDown={(e) => {
          if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') { e.preventDefault(); submit(); }
        }}
        disabled={!ready}
        placeholder={ready
          ? 'prompt — ⌘⏎ to generate'
          : usingWan
            ? 'set the Wan 2.2 checkpoint dir in ⚙ settings first…'
            : wanConfigured
              // Wan is set up and this mode cannot use it — name the way over
              // rather than asking for a checkpoint they deliberately skipped.
              ? 'Wan 2.2 is configured — switch to Video → model: Wan 2.2'
              : 'configure checkpoint in ⚙ settings first…'}
        rows={2}
        className="w-full bg-gray-800 border border-gray-700 rounded px-3 py-2 text-sm text-gray-100 disabled:opacity-60 resize-y min-h-[56px]"
      />
      <input
        value={neg}
        onChange={(e) => setNeg(e.target.value)}
        disabled={!ready}
        placeholder="negative prompt (optional)"
        className="w-full bg-gray-800 border border-gray-700 rounded px-3 py-1.5 text-sm text-gray-100 disabled:opacity-60"
      />
      {mode === 'image' && (
        <div className="flex flex-wrap items-center gap-2">
          <input
            ref={refInputRef}
            type="file"
            accept="image/*"
            multiple
            className="hidden"
            onChange={(e) => { addRefImages(e.target.files); e.target.value = ''; }}
          />
          <button
            type="button"
            disabled={!ready}
            onClick={() => refInputRef.current?.click()}
            className="text-xs px-2 py-1 rounded bg-gray-700 hover:bg-gray-600 text-gray-100 disabled:opacity-60"
            title="HiDream-O1 reference editing: condition generation on one or more reference images"
          >+ reference image</button>
          {refImages.map((r, i) => (
            <div key={i} className="relative">
              <img src={r.url} alt={`ref ${i + 1}`} className="h-12 w-12 object-cover rounded border border-gray-600" />
              <button
                type="button"
                onClick={() => removeRefImage(i)}
                className="absolute -top-1.5 -right-1.5 h-4 w-4 rounded-full bg-gray-900 border border-gray-600 text-gray-300 hover:text-white text-[10px] leading-none flex items-center justify-center"
                title="remove"
              >×</button>
            </div>
          ))}
          {refImages.length > 0 && (
            <span className="text-[11px] text-gray-500">reference editing (HiDream-O1)</span>
          )}
        </div>
      )}
      {mode === 'video' && videoBackend === 'wan' && (
        <div className="flex flex-wrap items-center gap-2">
          {([
            ['start', startFrame, setStartFrame, startInputRef],
            ['end', endFrame, setEndFrame, endInputRef],
          ] as const).map(([label, frame, set, ref]) => (
            <div key={label} className="flex items-center gap-1.5">
              <input
                ref={ref}
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => { pickFrame(e.target.files, set, frame); e.target.value = ''; }}
              />
              {frame ? (
                <div className="relative">
                  <img src={frame.url} alt={`${label} frame`}
                    className="h-12 w-12 object-cover rounded border border-gray-600" />
                  <button
                    type="button"
                    onClick={() => clearFrame(set, frame)}
                    className="absolute -top-1.5 -right-1.5 h-4 w-4 rounded-full bg-gray-900 border border-gray-600 text-gray-300 hover:text-white text-[10px] leading-none flex items-center justify-center"
                    title={`remove ${label} frame`}
                  >×</button>
                </div>
              ) : (
                <button
                  type="button"
                  disabled={!ready}
                  onClick={() => ref.current?.click()}
                  className="text-xs px-2 py-1 rounded bg-gray-700 hover:bg-gray-600 text-gray-100 disabled:opacity-60"
                  title={label === 'start'
                    ? 'Hold the first frame to this image'
                    : 'Hold the last frame to this image (off-distribution for this checkpoint — weaker than a start frame)'}
                >+ {label} frame</button>
              )}
            </div>
          ))}
          <span className="text-[11px] text-gray-500">
            {startFrame || endFrame ? 'image-to-video conditioning' : 'optional — both ends independent'}
          </span>
        </div>
      )}
      <div className="flex flex-wrap items-end gap-3">
        <Field label="steps">
          <input type="number"
            value={usingWan ? wanSteps : steps}
            onChange={(e) => (usingWan ? setWanSteps : setSteps)(Number(e.target.value))}
            min={1} max={200}
            className="w-16 sm:w-20 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-sm text-gray-100" />
        </Field>
        <Field label="cfg">
          <input type="number" step="0.1"
            value={usingWan ? wanCfg : cfg}
            onChange={(e) => (usingWan ? setWanCfg : setCfg)(Number(e.target.value))}
            min={0} max={30}
            className="w-16 sm:w-20 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-sm text-gray-100" />
        </Field>
        <Field label="seed">
          <input value={seed} onChange={(e) => setSeed(e.target.value)} placeholder="random" inputMode="numeric"
            className="w-20 sm:w-28 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-sm text-gray-100" />
        </Field>
        {mode === 'image' && (
          <Field label="batch">
            <input type="number" value={batch} onChange={(e) => setBatch(Number(e.target.value))} min={1} max={100}
              className="w-14 sm:w-16 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-sm text-gray-100" />
          </Field>
        )}
        {mode === 'image' && (
          <>
            <Field label="width">
              <input type="number" value={imgWidth} onChange={(e) => setImgWidth(Number(e.target.value))} step={16} min={256} max={2048}
                title="Krea 2 / Flux / HiDream output width (multiple of 16). SD/SDXL use their native size."
                className="w-16 sm:w-20 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-sm text-gray-100" />
            </Field>
            <Field label="height">
              <input type="number" value={imgHeight} onChange={(e) => setImgHeight(Number(e.target.value))} step={16} min={256} max={2048}
                title="Krea 2 / Flux / HiDream output height (multiple of 16). SD/SDXL use their native size."
                className="w-16 sm:w-20 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-sm text-gray-100" />
            </Field>
          </>
        )}
        {mode === 'image' && (
          <Field label="sampler (SD/SDXL)">
            <select value={sampler} onChange={(e) => setSampler(e.target.value)}
              className="bg-gray-800 border border-gray-700 rounded px-2 py-1 text-sm text-gray-100">
              <option value="ddim">DDIM</option>
              <option value="euler">Euler</option>
              <option value="euler_a">Euler a</option>
              <option value="dpmpp_2m">DPM++ 2M</option>
              <option value="lcm">LCM (needs LCM model)</option>
            </select>
          </Field>
        )}
        {mode === 'image' && sampler !== 'ddim' && sampler !== 'lcm' && (
          <label className="flex items-center gap-1 text-xs text-gray-300 pb-1" title="Karras sigma schedule">
            <input type="checkbox" checked={karras} onChange={(e) => setKarras(e.target.checked)} />
            Karras
          </label>
        )}
        {mode === 'video' && (
          <>
            <Field label="model">
              <select value={videoBackend}
                onChange={(e) => setVideoBackend(e.target.value as 'animatediff' | 'wan')}
                className="bg-gray-800 border border-gray-700 rounded px-2 py-1 text-sm text-gray-100">
                <option value="animatediff">AnimateDiff</option>
                <option value="wan">Wan 2.2</option>
              </select>
            </Field>
            <Field label="frames">
              <input type="number"
                value={usingWan ? wanFrames : numFrames}
                onChange={(e) => (usingWan ? setWanFrames : setNumFrames)(Number(e.target.value))}
                min={2} max={usingWan ? 121 : 64}
                className="w-14 sm:w-16 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-sm text-gray-100" />
            </Field>
            <Field label="fps">
              <input type="number"
                value={usingWan ? wanFps : fps}
                onChange={(e) => (usingWan ? setWanFps : setFps)(Number(e.target.value))}
                min={1} max={60}
                className="w-14 sm:w-16 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-sm text-gray-100" />
            </Field>
            {videoBackend === 'wan' && (
              <>
                <Field label="width">
                  <input type="number" value={wanWidth} onChange={(e) => setWanWidth(Number(e.target.value))} step={16} min={256} max={1280}
                    className="w-16 sm:w-20 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-sm text-gray-100" />
                </Field>
                <Field label="height">
                  <input type="number" value={wanHeight} onChange={(e) => setWanHeight(Number(e.target.value))} step={16} min={256} max={704}
                    className="w-16 sm:w-20 bg-gray-800 border border-gray-700 rounded px-2 py-1 text-sm text-gray-100" />
                </Field>
              </>
            )}
          </>
        )}
        <div className="ml-auto">
          {generating ? (
            <button onClick={onAbort} className="text-sm px-3 py-1.5 rounded bg-amber-700 hover:bg-amber-600 text-amber-50">
              Stop
            </button>
          ) : (
            <button onClick={submit} disabled={!ready || !prompt.trim()}
              className={`text-sm px-3 py-1.5 rounded disabled:bg-gray-800 disabled:text-gray-500 text-gray-100 ${
                mode === 'video' ? 'bg-purple-700 hover:bg-purple-600' : 'bg-blue-700 hover:bg-blue-600'
              }`}>
              {mode === 'video' ? 'Generate Video' : 'Generate'}
            </button>
          )}
        </div>
      </div>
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

// ----------------------------------------------------------------------------

function ResultArea({ progress, generating, lastError, recentLogs, gallery, onImageClick }: {
  progress: ReturnType<typeof useImageGen>['progress'];
  generating: boolean;
  lastError: string | null;
  recentLogs: string[];
  gallery: StoredImage[];
  onImageClick: (idx: number) => void;
}) {
  const latest = useMemo(() => gallery[0], [gallery]);
  const previewPath = progress?.outPath || latest?.path;
  const previewIdx = useMemo(() => {
    if (!previewPath) return -1;
    return gallery.findIndex((g) => g.path === previewPath);
  }, [previewPath, gallery]);

  return (
    <div className="flex-1 overflow-y-auto px-4 py-4">
      {generating && progress && (
        <div className="mb-3">
          <div className="flex items-center gap-2 text-xs text-gray-300 mb-1">
            <span>generating · step {progress.step}/{progress.total || '?'} · {progress.elapsedS.toFixed(1)}s</span>
          </div>
          <div className="w-full bg-gray-800 rounded h-1.5 overflow-hidden">
            <div
              className="bg-blue-500 h-full transition-all"
              style={{
                width: progress.total > 0
                  ? `${(progress.step / progress.total) * 100}%`
                  : '5%',
              }}
            />
          </div>
        </div>
      )}
      {lastError && (
        <div className="mb-3 text-xs px-3 py-2 rounded bg-red-900/40 text-red-200">{lastError}</div>
      )}
      {previewPath ? (
        <ImagePreview
          path={previewPath}
          caption={generating ? 'in progress…' : undefined}
          onClick={previewIdx >= 0 ? () => onImageClick(previewIdx) : undefined}
        />
      ) : (
        <div className="text-sm text-gray-500 italic">
          Configure the engine, enter a prompt, hit Generate. Output appears here.
        </div>
      )}
      {recentLogs.length > 0 && (
        <details className="mt-4">
          <summary className="text-xs text-gray-500 cursor-pointer">subprocess log ({recentLogs.length})</summary>
          <pre className="text-[11px] text-gray-400 font-mono mt-1 whitespace-pre-wrap leading-tight">
            {recentLogs.join('\n')}
          </pre>
        </details>
      )}
    </div>
  );
}

/** Base64-encode bytes without a filesystem round-trip.
 *
 *  Chunked because `String.fromCharCode(...bytes)` overflows the argument limit
 *  on anything above a few hundred KB — and a conditioning frame is routinely
 *  larger than that. */
function toBase64(bytes: Uint8Array): string {
  let bin = '';
  const CHUNK = 0x8000;
  for (let i = 0; i < bytes.length; i += CHUNK) {
    bin += String.fromCharCode(...bytes.subarray(i, i + CHUNK));
  }
  return btoa(bin);
}

function isVideoPath(path: string): boolean {
  return path.endsWith('.mp4') || path.endsWith('.webm') || path.startsWith('data:video/');
}

function ImagePreview({ path, caption, onClick }: { path: string; caption?: string; onClick?: () => void }) {
  const [src, setSrc] = useState<string | null>(null);
  useEffect(() => { imageSrc(path).then(setSrc); }, [path]);
  const isData = path.startsWith('data:');
  const isVideo = isVideoPath(path);
  return (
    <div className="flex flex-col items-start gap-2">
      {src && isVideo ? (
        <video
          src={src}
          autoPlay
          loop
          muted
          playsInline
          className={`max-w-full max-h-[70vh] rounded border border-gray-700 ${onClick ? 'cursor-pointer hover:ring-2 hover:ring-purple-500/50' : ''}`}
          onClick={onClick}
        />
      ) : src ? (
        <img
          src={src}
          alt=""
          className={`max-w-full max-h-[70vh] rounded border border-gray-700 ${onClick ? 'cursor-pointer hover:ring-2 hover:ring-blue-500/50' : ''}`}
          onClick={onClick}
        />
      ) : null}
      {caption && <div className="text-[11px] text-gray-400">{caption}</div>}
      {!isData && <div className="text-[11px] text-gray-500 break-all">{path}</div>}
    </div>
  );
}

// ----------------------------------------------------------------------------

function GalleryThumb({ image, onClick, onDelete }: {
  image: StoredImage;
  onClick: () => void;
  onDelete: () => Promise<void>;
}) {
  const [src, setSrc] = useState<string | null>(null);
  useEffect(() => { imageSrc(image.path).then(setSrc); }, [image.path]);
  return (
    <div className="group relative border-b border-gray-800 cursor-pointer" onClick={onClick}>
      {src && <img src={src} alt="" className="w-full h-32 object-cover" />}
      <div className="absolute inset-0 bg-gradient-to-t from-black/80 to-transparent opacity-0 group-hover:opacity-100 transition-opacity p-2 flex flex-col justify-end">
        <div className="text-[10px] text-gray-200 line-clamp-3">{image.prompt}</div>
        <div className="absolute top-1 left-1">
          <FeedbackButtons kind="image" targetId={image.id} layout="row" size={12} />
        </div>
        <button
          onClick={(e) => { e.preventDefault(); e.stopPropagation(); onDelete(); }}
          className="absolute top-1 right-1 text-[10px] px-1.5 py-0.5 rounded bg-red-900/70 hover:bg-red-800 text-red-100"
          title="delete (also removes file)"
        >
          ×
        </button>
      </div>
    </div>
  );
}

// ----------------------------------------------------------------------------
// Carousel lightbox — full-window overlay with arrow nav + autoplay.

function Carousel({ gallery, index, onIndexChange, onClose, onUseAsInput }: {
  gallery: StoredImage[];
  index: number;
  onIndexChange: (idx: number) => void;
  onClose: () => void;
  onUseAsInput?: (img: StoredImage) => void;
}) {
  const [src, setSrc] = useState<string | null>(null);
  const [autoplay, setAutoplay] = useState(false);
  const autoRef = useRef<ReturnType<typeof setInterval> | null>(null);
  const image = gallery[index];

  useEffect(() => {
    if (!image) { onClose(); return; }
    imageSrc(image.path).then(setSrc);
  }, [image, onClose]);

  const prev = useCallback(() => {
    onIndexChange((index - 1 + gallery.length) % gallery.length);
  }, [index, gallery.length, onIndexChange]);

  const next = useCallback(() => {
    onIndexChange((index + 1) % gallery.length);
  }, [index, gallery.length, onIndexChange]);

  // Keyboard navigation
  useEffect(() => {
    const handler = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
      else if (e.key === 'ArrowLeft') prev();
      else if (e.key === 'ArrowRight') next();
      else if (e.key === ' ') { e.preventDefault(); setAutoplay((a) => !a); }
    };
    window.addEventListener('keydown', handler);
    return () => window.removeEventListener('keydown', handler);
  }, [onClose, prev, next]);

  // Autoplay timer
  useEffect(() => {
    if (autoplay) {
      autoRef.current = setInterval(next, 5000);
    }
    return () => { if (autoRef.current) clearInterval(autoRef.current); };
  }, [autoplay, next]);

  if (!image) return null;

  const isData = image.path.startsWith('data:');

  return (
    <div
      className="fixed inset-0 z-[100] bg-black flex items-center justify-center"
      onClick={onClose}
    >
      {src && isVideoPath(image.path) ? (
        <video
          src={src}
          autoPlay loop muted playsInline controls
          className="absolute inset-0 w-full h-full object-contain"
          onClick={(e) => e.stopPropagation()}
        />
      ) : src ? (
        <img
          src={src}
          alt=""
          className="absolute inset-0 w-full h-full object-contain"
          onClick={(e) => e.stopPropagation()}
        />
      ) : null}

      {/* Overlaid controls — sit on top of the image */}

      {/* Top bar */}
      <div
        className="absolute top-0 left-0 right-0 flex items-center justify-between px-4 py-2 bg-gradient-to-b from-black/70 to-transparent z-10"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="text-sm text-white/80 max-w-[55%] truncate">
          {image.prompt}
        </div>
        <div className="flex items-center gap-2">
          <span className="text-xs text-white/50 tabular-nums">
            {index + 1}/{gallery.length}
          </span>
          {onUseAsInput && !isVideoPath(image.path) && (
            <button
              onClick={() => onUseAsInput(image)}
              className="text-xs px-2 py-1 rounded bg-white/10 text-white/70 hover:bg-white/20"
              title="Send to Inpaint as the source image (with or without a mask)"
            >
              ✎ Use as input
            </button>
          )}
          <button
            onClick={() => setAutoplay((a) => !a)}
            className={`text-xs px-2 py-1 rounded ${
              autoplay ? 'bg-blue-600 text-white' : 'bg-white/10 text-white/70 hover:bg-white/20'
            }`}
          >
            {autoplay ? '⏸' : '▶'}
          </button>
          <button
            onClick={onClose}
            className="text-xs px-2 py-1 rounded bg-white/10 text-white/70 hover:bg-white/20"
          >
            ✕
          </button>
        </div>
      </div>

      {/* Arrow buttons — overlaid on the image */}
      {gallery.length > 1 && (
        <>
          <button
            onClick={(e) => { e.stopPropagation(); prev(); }}
            className="absolute left-2 top-1/2 -translate-y-1/2 text-3xl text-white/60 hover:text-white bg-black/30 hover:bg-black/60 rounded-full w-11 h-11 flex items-center justify-center z-10 backdrop-blur-sm"
          >
            ‹
          </button>
          <button
            onClick={(e) => { e.stopPropagation(); next(); }}
            className="absolute right-2 top-1/2 -translate-y-1/2 text-3xl text-white/60 hover:text-white bg-black/30 hover:bg-black/60 rounded-full w-11 h-11 flex items-center justify-center z-10 backdrop-blur-sm"
          >
            ›
          </button>
        </>
      )}

      {/* Bottom info */}
      <div
        className="absolute bottom-0 left-0 right-0 px-4 py-2 flex flex-wrap items-center gap-3 text-xs text-white/40 bg-gradient-to-t from-black/70 to-transparent z-10"
        onClick={(e) => e.stopPropagation()}
      >
        {image.seed != null && <span>seed: {image.seed}</span>}
        {image.steps != null && <span>steps: {image.steps}</span>}
        {image.cfg_scale != null && <span>cfg: {image.cfg_scale}</span>}
        {!isData && <span className="truncate max-w-[40%]">{image.path}</span>}
        <span className="hidden sm:inline ml-auto text-[10px] text-white/25">← → · Space · Esc</span>
      </div>
    </div>
  );
}
