// Zero-dependency, XSS-safe, streaming-friendly Markdown renderer for LLM messages.
// Supports headings, paragraphs, bold/italic/strikethrough, inline code, links,
// fenced code blocks (with language label and one-click Copy button, including
// unclosed blocks while streaming), blockquotes, lists (nested & task lists),
// horizontal rules, and GFM tables.

import { Fragment, useEffect, useRef, useState, type ReactNode } from 'react';

type Align = 'left' | 'center' | 'right' | null;

type Block =
  | { type: 'code'; lang: string; code: string; unclosed: boolean }
  | { type: 'heading'; level: number; text: string }
  | { type: 'hr' }
  | { type: 'blockquote'; blocks: Block[] }
  | { type: 'table'; headers: string[]; alignments: Align[]; rows: string[][] }
  | { type: 'list'; ordered: boolean; start: number; items: ListItem[] }
  | { type: 'paragraph'; text: string };

interface ListItem {
  checked: boolean | null;
  text: string;
  children: Block[];
}

const FENCE_OPEN_RE = /^ {0,3}(`{3,}|~{3,})([^\n]*)$/;
const HEADING_RE = /^ {0,3}(#{1,6})(?:\s+(.*?))?\s*#*\s*$/;
const HR_RE = /^ {0,3}(?:(?:\*\s*){3,}|(?:-\s*){3,}|(?:_\s*){3,})$/;
const BLOCKQUOTE_RE = /^ {0,3}>\s?(.*)$/;
const UL_RE = /^([ \t]*)([-*+])\s+(.*)$/;
const OL_RE = /^([ \t]*)(\d+)[.)]\s+(.*)$/;
const TASK_RE = /^\[([ xX])\]\s+(.*)$/;
const TABLE_SEP_RE = /^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$/;
const TABLE_SINGLE_SEP_RE = /^\s*\|\s*:?-{3,}:?\s*\|\s*$/;

function indentWidth(ws: string): number {
  let n = 0;
  for (let i = 0; i < ws.length; i++) {
    n += ws[i] === '\t' ? 2 : 1;
  }
  return n;
}

function splitTableRow(line: string): string[] {
  let s = line.trim();
  if (s.startsWith('|')) s = s.slice(1);
  if (s.endsWith('|') && !s.endsWith('\\|')) s = s.slice(0, -1);

  const cells: string[] = [];
  let cur = '';
  let inCode = false;
  for (let i = 0; i < s.length; i++) {
    const ch = s[i];
    if (ch === '\\' && i + 1 < s.length && s[i + 1] === '|') {
      cur += '|';
      i++;
      continue;
    }
    if (ch === '`') {
      inCode = !inCode;
      cur += ch;
      continue;
    }
    if (ch === '|' && !inCode) {
      cells.push(cur.trim());
      cur = '';
      continue;
    }
    cur += ch;
  }
  cells.push(cur.trim());
  return cells;
}

function isTableStart(lines: string[], i: number): boolean {
  if (i + 1 >= lines.length) return false;
  const header = lines[i];
  const sep = lines[i + 1];
  if (!header.includes('|')) return false;
  if (!TABLE_SEP_RE.test(sep) && !TABLE_SINGLE_SEP_RE.test(sep)) return false;
  const headerCells = splitTableRow(header);
  const sepCells = splitTableRow(sep);
  return headerCells.length > 0 && sepCells.length === headerCells.length;
}

function parseAlignments(sepLine: string): Align[] {
  return splitTableRow(sepLine).map((cell) => {
    const trimmed = cell.trim();
    const left = trimmed.startsWith(':');
    const right = trimmed.endsWith(':');
    if (left && right) return 'center';
    if (right) return 'right';
    if (left) return 'left';
    return null;
  });
}

function isBlockOpener(lines: string[], i: number): boolean {
  const line = lines[i];
  if (!line.trim()) return true;
  if (FENCE_OPEN_RE.test(line)) return true;
  if (HEADING_RE.test(line)) return true;
  if (HR_RE.test(line)) return true;
  if (BLOCKQUOTE_RE.test(line)) return true;
  if (UL_RE.test(line) || OL_RE.test(line)) return true;
  if (isTableStart(lines, i)) return true;
  return false;
}

export function parseMarkdownBlocks(raw: string): Block[] {
  const normalized = raw.replace(/\r\n?/g, '\n');
  const lines = normalized.split('\n');
  const blocks: Block[] = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    // Blank lines
    if (!line.trim()) {
      i++;
      continue;
    }

    // Fenced code block (``` or ~~~), supports unclosed fences during streaming
    const fenceMatch = FENCE_OPEN_RE.exec(line);
    if (fenceMatch) {
      const fenceStr = fenceMatch[1];
      const fenceChar = fenceStr[0];
      const fenceLen = fenceStr.length;
      const info = fenceMatch[2].trim();
      const lang = info.split(/\s+/)[0] ?? '';
      const closeRe = new RegExp(`^ {0,3}${fenceChar}{${fenceLen},}\\s*$`);
      const codeLines: string[] = [];
      let unclosed = true;
      i++;
      while (i < lines.length) {
        if (closeRe.test(lines[i])) {
          unclosed = false;
          i++;
          break;
        }
        codeLines.push(lines[i]);
        i++;
      }
      blocks.push({
        type: 'code',
        lang,
        code: codeLines.join('\n'),
        unclosed,
      });
      continue;
    }

    // ATX heading
    const headingMatch = HEADING_RE.exec(line);
    if (headingMatch) {
      blocks.push({
        type: 'heading',
        level: headingMatch[1].length,
        text: (headingMatch[2] ?? '').trim(),
      });
      i++;
      continue;
    }

    // Horizontal rule
    if (HR_RE.test(line)) {
      blocks.push({ type: 'hr' });
      i++;
      continue;
    }

    // Blockquote
    if (BLOCKQUOTE_RE.test(line)) {
      const quoteLines: string[] = [];
      while (i < lines.length) {
        const m = BLOCKQUOTE_RE.exec(lines[i]);
        if (!m) break;
        quoteLines.push(m[1]);
        i++;
      }
      blocks.push({
        type: 'blockquote',
        blocks: parseMarkdownBlocks(quoteLines.join('\n')),
      });
      continue;
    }

    // GFM table
    if (isTableStart(lines, i)) {
      const headers = splitTableRow(lines[i]);
      const alignments = parseAlignments(lines[i + 1]);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length) {
        const rowLine = lines[i];
        if (!rowLine.trim() || !rowLine.includes('|')) break;
        if (FENCE_OPEN_RE.test(rowLine) || HEADING_RE.test(rowLine)) break;
        rows.push(splitTableRow(rowLine));
        i++;
      }
      blocks.push({ type: 'table', headers, alignments, rows });
      continue;
    }

    // Unordered or ordered list (with nested sub-lists & task items)
    const ulStart = UL_RE.exec(line);
    const olStart = !ulStart ? OL_RE.exec(line) : null;
    if (ulStart || olStart) {
      const ordered = Boolean(olStart);
      const baseIndent = indentWidth((ulStart ?? olStart)![1]);
      const start = olStart ? Math.max(1, parseInt(olStart[2], 10) || 1) : 1;
      const items: ListItem[] = [];

      while (i < lines.length) {
        const cur = lines[i];
        if (!cur.trim()) {
          // Allow single blank line between list items if next non-blank line continues this list
          let j = i + 1;
          while (j < lines.length && !lines[j].trim()) j++;
          if (j < lines.length) {
            const nextM = ordered ? OL_RE.exec(lines[j]) : UL_RE.exec(lines[j]);
            if (nextM && indentWidth(nextM[1]) === baseIndent) {
              i = j;
              continue;
            }
          }
          break;
        }

        const m = ordered ? OL_RE.exec(cur) : UL_RE.exec(cur);
        if (!m || indentWidth(m[1]) !== baseIndent) break;

        let itemText = m[3];
        let checked: boolean | null = null;
        if (!ordered) {
          const tm = TASK_RE.exec(itemText);
          if (tm) {
            checked = tm[1].toLowerCase() === 'x';
            itemText = tm[2];
          }
        }
        i++;

        const subLines: string[] = [];
        const textLines: string[] = [itemText];
        while (i < lines.length) {
          const next = lines[i];
          if (!next.trim()) {
            // Check if indented content continues after blank line
            let j = i + 1;
            while (j < lines.length && !lines[j].trim()) j++;
            if (j < lines.length) {
              const nextWs = /^([ \t]*)/.exec(lines[j])![1];
              if (indentWidth(nextWs) > baseIndent) {
                subLines.push('');
                i++;
                continue;
              }
            }
            break;
          }
          const nextWs = /^([ \t]*)/.exec(next)![1];
          const nextIndent = indentWidth(nextWs);
          if (nextIndent > baseIndent) {
            subLines.push(next);
            i++;
          } else if (
            !UL_RE.test(next) &&
            !OL_RE.test(next) &&
            !isBlockOpener(lines, i) &&
            subLines.length === 0
          ) {
            // Lazy continuation line belonging to the same list item
            textLines.push(next.trim());
            i++;
          } else {
            break;
          }
        }

        let children: Block[] = [];
        if (subLines.length > 0) {
          // Dedent by the minimum indentation across non-blank child lines so
          // 3-space indented code blocks under `1. ` copy without stray leading spaces.
          let minSubIndent = Infinity;
          for (const sl of subLines) {
            if (!sl.trim()) continue;
            const w = indentWidth(/^([ \t]*)/.exec(sl)![1]);
            if (w < minSubIndent) minSubIndent = w;
          }
          const stripCols = Number.isFinite(minSubIndent) ? minSubIndent : baseIndent + 2;
          const dedented = subLines.map((sl) => {
            if (!sl.trim()) return '';
            let removed = 0;
            let idx = 0;
            while (idx < sl.length && removed < stripCols) {
              if (sl[idx] === '\t') {
                removed += 2;
                idx++;
              } else if (sl[idx] === ' ') {
                removed += 1;
                idx++;
              } else {
                break;
              }
            }
            return sl.slice(idx);
          });
          const subBlocks = parseMarkdownBlocks(dedented.join('\n'));
          // Merge plain continuation paragraphs back if there are no nested lists/code/etc.
          if (subBlocks.length === 1 && subBlocks[0].type === 'paragraph') {
            textLines.push(subBlocks[0].text);
          } else {
            children = subBlocks;
          }
        }

        items.push({
          checked,
          text: textLines.join('\n'),
          children,
        });
      }

      blocks.push({ type: 'list', ordered, start, items });
      continue;
    }

    // Paragraph (collect until blank line or block opener)
    const paraLines: string[] = [line];
    i++;
    while (i < lines.length && !isBlockOpener(lines, i)) {
      paraLines.push(lines[i]);
      i++;
    }
    blocks.push({ type: 'paragraph', text: paraLines.join('\n') });
  }

  return blocks;
}

function isWordChar(ch: string | undefined): boolean {
  return ch != null && /[A-Za-z0-9]/.test(ch);
}

function isSafeHref(rawUrl: string): string | null {
  const trimmed = rawUrl.trim();
  if (!trimmed) return null;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol === 'http:' || parsed.protocol === 'https:' || parsed.protocol === 'mailto:') {
      return parsed.href;
    }
  } catch {
    return null;
  }
  return null;
}

function findMatchingDelim(text: string, from: number, delim: string, checkBoundary: boolean): number {
  let idx = from;
  while (idx < text.length) {
    const pos = text.indexOf(delim, idx);
    if (pos === -1) return -1;
    if (pos > from && text[pos - 1] === '\\') {
      idx = pos + 1;
      continue;
    }
    // Avoid closing immediately after whitespace
    if (pos > from && /\s/.test(text[pos - 1])) {
      idx = pos + 1;
      continue;
    }
    if (checkBoundary && isWordChar(text[pos + delim.length])) {
      idx = pos + 1;
      continue;
    }
    return pos;
  }
  return -1;
}

function parseLinkAt(text: string, start: number): { label: string; url: string; end: number } | null {
  if (text[start] !== '[') return null;
  // Find matching ']' (allowing one level of nested brackets)
  let depth = 0;
  let closeBracket = -1;
  for (let i = start; i < text.length; i++) {
    if (text[i] === '\\') {
      i++;
      continue;
    }
    if (text[i] === '[') depth++;
    else if (text[i] === ']') {
      depth--;
      if (depth === 0) {
        closeBracket = i;
        break;
      }
    }
  }
  if (closeBracket === -1 || text[closeBracket + 1] !== '(') return null;

  // Find matching ')' (allowing balanced parens inside URLs like Wikipedia links)
  let pDepth = 0;
  let closeParen = -1;
  for (let i = closeBracket + 1; i < text.length; i++) {
    if (text[i] === '\\') {
      i++;
      continue;
    }
    if (text[i] === '(') pDepth++;
    else if (text[i] === ')') {
      pDepth--;
      if (pDepth === 0) {
        closeParen = i;
        break;
      }
    } else if (text[i] === '\n') {
      return null;
    }
  }
  if (closeParen === -1) return null;

  const label = text.slice(start + 1, closeBracket);
  const urlPart = text.slice(closeBracket + 2, closeParen).trim();
  // Strip optional link title: `https://example.com "title"`
  const url = urlPart.split(/\s+/)[0] ?? '';
  return { label, url, end: closeParen + 1 };
}

function renderInline(text: string, keyPrefix: string, depth = 0): ReactNode[] {
  if (depth > 6) return [text];
  const nodes: ReactNode[] = [];
  let buf = '';
  let i = 0;
  let k = 0;

  const flush = () => {
    if (buf.length > 0) {
      nodes.push(buf);
      buf = '';
    }
  };

  while (i < text.length) {
    const ch = text[i];

    // Newline inside paragraph -> <br />
    if (ch === '\n') {
      flush();
      nodes.push(<br key={`${keyPrefix}-br-${k++}`} />);
      i++;
      continue;
    }

    // Backslash escape for punctuation
    if (ch === '\\' && i + 1 < text.length && /[\\`*_{}[\]()#+\-.!|~>]/.test(text[i + 1])) {
      buf += text[i + 1];
      i += 2;
      continue;
    }

    // Inline code span (`code` or ``code with ` inside``)
    if (ch === '`') {
      let ticks = 1;
      while (i + ticks < text.length && text[i + ticks] === '`') ticks++;
      const delim = '`'.repeat(ticks);
      let close = text.indexOf(delim, i + ticks);
      while (close !== -1) {
        // Ensure exact tick run length
        const beforeOk = close === 0 || text[close - 1] !== '`';
        const afterOk = close + ticks >= text.length || text[close + ticks] !== '`';
        if (beforeOk && afterOk) break;
        close = text.indexOf(delim, close + 1);
      }
      if (close !== -1) {
        let code = text.slice(i + ticks, close);
        if (code.length >= 2 && code.startsWith(' ') && code.endsWith(' ') && code.trim().length > 0) {
          code = code.slice(1, -1);
        }
        flush();
        nodes.push(
          <code
            key={`${keyPrefix}-code-${k++}`}
            className="rounded bg-gray-950/75 border border-gray-700/70 px-1 py-0.5 font-mono text-[12px] text-sky-200 break-words"
          >
            {code}
          </code>,
        );
        i = close + ticks;
        continue;
      }
      buf += delim;
      i += ticks;
      continue;
    }

    // Link [label](url)
    if (ch === '[') {
      const link = parseLinkAt(text, i);
      if (link) {
        const safeHref = isSafeHref(link.url);
        if (safeHref) {
          flush();
          nodes.push(
            <a
              key={`${keyPrefix}-a-${k++}`}
              href={safeHref}
              target="_blank"
              rel="noopener noreferrer"
              className="text-sky-300 underline decoration-sky-400/60 hover:text-sky-200 break-all"
            >
              {renderInline(link.label, `${keyPrefix}-al-${k}`, depth + 1)}
            </a>,
          );
          i = link.end;
          continue;
        }
      }
    }

    // Bold + italic (***...***)
    if (text.startsWith('***', i) && !/\s/.test(text[i + 3] ?? ' ')) {
      const close = findMatchingDelim(text, i + 3, '***', false);
      if (close !== -1 && close > i + 3) {
        flush();
        nodes.push(
          <strong key={`${keyPrefix}-bi-${k++}`} className="font-semibold italic text-gray-50">
            {renderInline(text.slice(i + 3, close), `${keyPrefix}-bi-${k}`, depth + 1)}
          </strong>,
        );
        i = close + 3;
        continue;
      }
    }

    // Bold (**...** or __...__)
    if (
      (text.startsWith('**', i) && !/\s/.test(text[i + 2] ?? ' ')) ||
      (text.startsWith('__', i) && !isWordChar(text[i - 1]) && !/\s/.test(text[i + 2] ?? ' '))
    ) {
      const delim = text.slice(i, i + 2);
      const close = findMatchingDelim(text, i + 2, delim, delim === '__');
      if (close !== -1 && close > i + 2) {
        flush();
        nodes.push(
          <strong key={`${keyPrefix}-b-${k++}`} className="font-semibold text-gray-50">
            {renderInline(text.slice(i + 2, close), `${keyPrefix}-b-${k}`, depth + 1)}
          </strong>,
        );
        i = close + 2;
        continue;
      }
    }

    // Strikethrough (~~...~~)
    if (text.startsWith('~~', i) && !/\s/.test(text[i + 2] ?? ' ')) {
      const close = findMatchingDelim(text, i + 2, '~~', false);
      if (close !== -1 && close > i + 2) {
        flush();
        nodes.push(
          <del key={`${keyPrefix}-del-${k++}`} className="line-through text-gray-400">
            {renderInline(text.slice(i + 2, close), `${keyPrefix}-del-${k}`, depth + 1)}
          </del>,
        );
        i = close + 2;
        continue;
      }
    }

    // Italic (*...* or _..._, avoiding snake_case underscores)
    if (
      (ch === '*' && text[i + 1] !== '*' && !/\s/.test(text[i + 1] ?? ' ')) ||
      (ch === '_' && text[i + 1] !== '_' && !isWordChar(text[i - 1]) && !/\s/.test(text[i + 1] ?? ' '))
    ) {
      const close = findMatchingDelim(text, i + 1, ch, ch === '_');
      if (close !== -1 && close > i + 1) {
        flush();
        nodes.push(
          <em key={`${keyPrefix}-i-${k++}`} className="italic">
            {renderInline(text.slice(i + 1, close), `${keyPrefix}-i-${k}`, depth + 1)}
          </em>,
        );
        i = close + 1;
        continue;
      }
    }

    buf += ch;
    i++;
  }

  flush();
  return nodes;
}

async function copyTextToClipboard(text: string): Promise<boolean> {
  if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall through to execCommand fallback (e.g. non-secure LAN HTTP or WebView focus quirk)
    }
  }
  try {
    const ta = document.createElement('textarea');
    ta.value = text;
    ta.setAttribute('readonly', '');
    ta.style.position = 'fixed';
    ta.style.opacity = '0';
    ta.style.pointerEvents = 'none';
    document.body.appendChild(ta);
    ta.select();
    const ok = document.execCommand('copy');
    document.body.removeChild(ta);
    return ok;
  } catch {
    return false;
  }
}

function CodeBlock({ lang, code, unclosed }: { lang: string; code: string; unclosed: boolean }) {
  const [copied, setCopied] = useState(false);
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (timerRef.current != null) window.clearTimeout(timerRef.current);
    };
  }, []);

  async function onCopy() {
    const ok = await copyTextToClipboard(code);
    if (!ok) return;
    setCopied(true);
    if (timerRef.current != null) window.clearTimeout(timerRef.current);
    timerRef.current = window.setTimeout(() => setCopied(false), 1800);
  }

  return (
    <div className="my-1.5 rounded-md border border-gray-700/80 bg-gray-950/85 overflow-hidden">
      <div className="flex items-center justify-between gap-4 px-2.5 py-1 bg-gray-900/90 border-b border-gray-700/70 text-[11px]">
        <div className="flex items-center gap-2 min-w-0">
          <span className="font-mono text-gray-400 truncate">
            {lang || 'text'}
          </span>
          {unclosed && (
            <span className="text-[10px] text-sky-400/80 animate-pulse">streaming…</span>
          )}
        </div>
        <button
          type="button"
          onClick={onCopy}
          className={`shrink-0 inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] transition-colors cursor-pointer ${
            copied
              ? 'bg-emerald-900/60 text-emerald-200 border border-emerald-700/70'
              : 'bg-gray-800 hover:bg-gray-700 text-gray-300 hover:text-gray-100 border border-gray-700'
          }`}
          title="Copy code to clipboard"
        >
          {copied ? (
            <>
              <svg className="w-3 h-3" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M3 8.5L6.5 12L13 4.5" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              <span>Copied</span>
            </>
          ) : (
            <>
              <svg className="w-3 h-3" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5">
                <rect x="5.5" y="5.5" width="8" height="8" rx="1.2" />
                <path d="M10.5 5.5V3.7A1.2 1.2 0 0 0 9.3 2.5H3.7A1.2 1.2 0 0 0 2.5 3.7V9.3A1.2 1.2 0 0 0 3.7 10.5H5.5" />
              </svg>
              <span>Copy</span>
            </>
          )}
        </button>
      </div>
      <pre className="p-3 overflow-x-auto text-[12px] font-mono leading-relaxed text-gray-100">
        <code className="whitespace-pre">{code}</code>
      </pre>
    </div>
  );
}

function alignClass(align: Align): string {
  if (align === 'center') return 'text-center';
  if (align === 'right') return 'text-right';
  return 'text-left';
}

function renderBlocks(blocks: Block[], keyPrefix: string): ReactNode {
  return blocks.map((block, idx) => {
    const key = `${keyPrefix}-${idx}`;
    switch (block.type) {
      case 'code':
        return <CodeBlock key={key} lang={block.lang} code={block.code} unclosed={block.unclosed} />;

      case 'heading': {
        const content = renderInline(block.text, key);
        const cls =
          block.level === 1
            ? 'text-base font-semibold text-gray-50 mt-2 first:mt-0 border-b border-gray-700/60 pb-1'
            : block.level === 2
              ? 'text-[15px] font-semibold text-gray-50 mt-2 first:mt-0'
              : block.level === 3
                ? 'text-sm font-semibold text-gray-100 mt-1.5 first:mt-0'
                : 'text-xs font-semibold uppercase tracking-wide text-gray-300 mt-1.5 first:mt-0';
        if (block.level === 1) return <h1 key={key} className={cls}>{content}</h1>;
        if (block.level === 2) return <h2 key={key} className={cls}>{content}</h2>;
        if (block.level === 3) return <h3 key={key} className={cls}>{content}</h3>;
        if (block.level === 4) return <h4 key={key} className={cls}>{content}</h4>;
        if (block.level === 5) return <h5 key={key} className={cls}>{content}</h5>;
        return <h6 key={key} className={cls}>{content}</h6>;
      }

      case 'hr':
        return <hr key={key} className="my-2 border-gray-700" />;

      case 'blockquote':
        return (
          <blockquote
            key={key}
            className="my-1.5 border-l-2 border-gray-500 pl-3 text-gray-300 space-y-1.5"
          >
            {renderBlocks(block.blocks, `${key}-bq`)}
          </blockquote>
        );

      case 'table':
        return (
          <div key={key} className="my-1.5 overflow-x-auto rounded border border-gray-700/80">
            <table className="min-w-full border-collapse text-xs">
              <thead className="bg-gray-900/70">
                <tr>
                  {block.headers.map((h, ci) => (
                    <th
                      key={`${key}-th-${ci}`}
                      className={`px-2.5 py-1.5 font-semibold text-gray-100 border-b border-gray-700 ${alignClass(block.alignments[ci] ?? null)}`}
                    >
                      {renderInline(h, `${key}-th-${ci}`)}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {block.rows.map((row, ri) => (
                  <tr key={`${key}-tr-${ri}`} className="border-t border-gray-700/50 odd:bg-gray-900/20">
                    {block.headers.map((_, ci) => (
                      <td
                        key={`${key}-td-${ri}-${ci}`}
                        className={`px-2.5 py-1.5 text-gray-200 ${alignClass(block.alignments[ci] ?? null)}`}
                      >
                        {renderInline(row[ci] ?? '', `${key}-td-${ri}-${ci}`)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        );

      case 'list': {
        const ListTag = block.ordered ? 'ol' : 'ul';
        const listCls = block.ordered
          ? 'list-decimal pl-5 space-y-1'
          : 'list-disc pl-5 space-y-1';
        return (
          <ListTag
            key={key}
            start={block.ordered && block.start !== 1 ? block.start : undefined}
            className={listCls}
          >
            {block.items.map((item, ii) => (
              <li
                key={`${key}-li-${ii}`}
                className={item.checked !== null ? 'list-none -ml-4 flex items-start gap-1.5' : undefined}
              >
                {item.checked !== null && (
                  <input
                    type="checkbox"
                    checked={item.checked}
                    readOnly
                    className="mt-1 rounded border-gray-600 bg-gray-900 accent-sky-500 pointer-events-none shrink-0"
                  />
                )}
                <div className="min-w-0 flex-1 space-y-1">
                  <div>{renderInline(item.text, `${key}-li-${ii}`)}</div>
                  {item.children.length > 0 && renderBlocks(item.children, `${key}-li-${ii}-sub`)}
                </div>
              </li>
            ))}
          </ListTag>
        );
      }

      case 'paragraph':
        return (
          <p key={key} className="leading-relaxed break-words">
            {renderInline(block.text, key)}
          </p>
        );
    }
  });
}

export default function MarkdownContent({ text }: { text: string }) {
  const blocks = parseMarkdownBlocks(text);
  return (
    <div className="space-y-2 text-sm leading-relaxed break-words min-w-0">
      {blocks.length > 0 ? renderBlocks(blocks, 'md') : <Fragment />}
    </div>
  );
}
