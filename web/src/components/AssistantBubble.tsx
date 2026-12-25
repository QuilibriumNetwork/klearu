// Renders one assistant message, parsing `<think>...</think>` reasoning traces
// (including prefilled traces ending in `</think>`) and tool-call / tool-result
// blocks into compact collapsible cards so the transcript stays readable.

import { useState } from 'react';
import { parseSegments, type Segment } from '../lib/segments';
import FeedbackButtons from './FeedbackButtons';
import MarkdownContent from './MarkdownContent';

interface ParsedThinking {
  thinking: string | null;
  answer: string;
  stillThinking: boolean;
}

function splitThinkingBlocks(raw: string): ParsedThinking {
  if (!raw) return { thinking: null, answer: '', stillThinking: false };

  const lower = raw.toLowerCase();
  if (lower.includes('<think>')) {
    const thoughts: string[] = [];
    const answers: string[] = [];
    let cursor = 0;
    let stillThinking = false;
    while (cursor < raw.length) {
      const openIdx = lower.indexOf('<think>', cursor);
      if (openIdx === -1) {
        answers.push(raw.slice(cursor));
        break;
      }
      if (openIdx > cursor) {
        answers.push(raw.slice(cursor, openIdx));
      }
      const afterOpen = openIdx + '<think>'.length;
      const closeIdx = lower.indexOf('</think>', afterOpen);
      if (closeIdx === -1) {
        stillThinking = true;
        const partial = raw.slice(afterOpen).trim();
        if (partial) thoughts.push(partial);
        break;
      }
      const chunk = raw.slice(afterOpen, closeIdx).trim();
      if (chunk) thoughts.push(chunk);
      cursor = closeIdx + '</think>'.length;
    }
    const thinking = thoughts.join('\n\n').trim();
    const answer = answers.join('').trim();
    return {
      thinking: thinking.length > 0 ? thinking : null,
      answer,
      stillThinking,
    };
  }

  // Handle prefilled reasoning traces (`...reasoning...</think>Final answer`)
  // where `<think>` was part of the prompt prefill or saved by an older build.
  if (lower.includes('</think>')) {
    const closeIdx = lower.lastIndexOf('</think>');
    const thinking = raw.slice(0, closeIdx).trim();
    const answer = raw.slice(closeIdx + '</think>'.length).trim();
    return {
      thinking: thinking.length > 0 ? thinking : null,
      answer,
      stillThinking: false,
    };
  }

  return { thinking: null, answer: raw, stillThinking: false };
}

export default function AssistantBubble({ text, streaming = false, messageId, onUserVectorChanged }: {
  text: string;
  streaming?: boolean;
  /** When set, render thumbs-up/down that ripple into the user steering vector. */
  messageId?: number;
  onUserVectorChanged?: () => void;
}) {
  const { thinking, answer, stillThinking } = splitThinkingBlocks(text);
  const segments = parseSegments(answer);
  return (
    <div className="flex items-start gap-2 max-w-[80%] min-w-0">
      <div className="rounded-lg px-3 py-2 text-sm bg-gray-800 text-gray-100 space-y-2 flex-1 min-w-0">
        {(thinking !== null || (streaming && stillThinking)) && (
          <ThinkingCard text={thinking ?? ''} active={streaming && stillThinking} />
        )}
        {segments.length === 0 && streaming && !stillThinking && (
          <span className="inline-block w-1.5 h-3.5 bg-gray-400 animate-pulse align-middle" />
        )}
        {segments.map((s, i) => <SegmentView key={i} seg={s} />)}
        {streaming && segments.length > 0 && !stillThinking && (
          <span className="ml-0.5 inline-block w-1.5 h-3.5 bg-gray-400 animate-pulse align-middle" />
        )}
      </div>
      {messageId != null && !streaming && (
        <FeedbackButtons
          kind="chat_message"
          targetId={messageId}
          layout="stack"
          onUserVectorChanged={onUserVectorChanged}
        />
      )}
    </div>
  );
}

function ThinkingCard({ text, active }: { text: string; active: boolean }) {
  const [open, setOpen] = useState(false);
  const expanded = open || active;
  return (
    <div className="rounded border border-amber-800/50 bg-amber-950/25 px-2.5 py-1.5 text-xs">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        className="w-full flex items-center gap-1.5 text-left text-amber-300/90 hover:text-amber-200"
      >
        <span className={`inline-block w-1.5 h-1.5 rounded-full ${active ? 'bg-amber-400 animate-pulse' : 'bg-amber-500/70'}`} />
        <span className="font-medium">{active ? 'Thinking…' : 'Thought process'}</span>
        <span className="ml-auto text-[10px] text-amber-400/80">{expanded ? '▾' : '▸'}</span>
      </button>
      {expanded && text && (
        <div className="mt-1.5 pt-1.5 border-t border-amber-900/40 text-[12px] text-amber-100/80 whitespace-pre-wrap leading-relaxed">
          {text}
          {active && (
            <span className="ml-0.5 inline-block w-1.5 h-3 bg-amber-300/80 animate-pulse align-middle" />
          )}
        </div>
      )}
    </div>
  );
}

function SegmentView({ seg }: { seg: Segment }) {
  if (seg.kind === 'text') {
    return <MarkdownContent text={seg.text} />;
  }
  if (seg.kind === 'tool_call') return <ToolCallCard seg={seg} />;
  return <ToolResultCard seg={seg} />;
}

function ToolCallCard({ seg }: { seg: Extract<Segment, { kind: 'tool_call' }> }) {
  const [open, setOpen] = useState(false);
  return (
    <button
      type="button"
      onClick={() => setOpen((o) => !o)}
      className="block w-full text-left bg-blue-950/50 border border-blue-900/60 rounded px-2 py-1 hover:bg-blue-950/70 transition-colors"
    >
      <div className="flex items-center gap-2 text-xs">
        <span className="text-blue-300">🛠</span>
        <span className="font-medium text-blue-100">{seg.name}</span>
        {seg.parseError && (
          <span className="text-red-300 text-[10px]">bad JSON: {seg.parseError}</span>
        )}
        <span className="ml-auto text-blue-400 text-[10px]">{open ? '▾' : '▸'}</span>
      </div>
      {open && (
        <pre className="mt-1 text-[11px] text-blue-200 whitespace-pre-wrap font-mono overflow-x-auto">
          {seg.parseError ? seg.rawBody : JSON.stringify(seg.args, null, 2)}
        </pre>
      )}
    </button>
  );
}

function ToolResultCard({ seg }: { seg: Extract<Segment, { kind: 'tool_result' }> }) {
  const [open, setOpen] = useState(false);
  const result = seg.result as { ok?: boolean; result?: unknown; code?: string; message?: string };
  const ok = result?.ok === true;
  return (
    <button
      type="button"
      onClick={() => setOpen((o) => !o)}
      className={`block w-full text-left rounded px-2 py-1 transition-colors border ${
        ok
          ? 'bg-emerald-950/40 border-emerald-900/60 hover:bg-emerald-950/60'
          : 'bg-red-950/40 border-red-900/60 hover:bg-red-950/60'
      }`}
    >
      <div className="flex items-center gap-2 text-xs">
        <span className={ok ? 'text-emerald-300' : 'text-red-300'}>{ok ? '✓' : '✗'}</span>
        <span className={`font-medium ${ok ? 'text-emerald-100' : 'text-red-100'}`}>
          {seg.name}
        </span>
        {!ok && result?.code && (
          <span className="text-red-300 text-[10px]">{result.code}</span>
        )}
        <span className={`ml-auto text-[10px] ${ok ? 'text-emerald-400' : 'text-red-400'}`}>
          {open ? '▾' : '▸'}
        </span>
      </div>
      {open && (
        <pre className={`mt-1 text-[11px] whitespace-pre-wrap font-mono overflow-x-auto ${
          ok ? 'text-emerald-200' : 'text-red-200'
        }`}>
          {JSON.stringify(ok ? result.result : { code: result.code, message: result.message }, null, 2)}
        </pre>
      )}
    </button>
  );
}
