import React, { useState } from 'react';
import { Check, Copy } from 'lucide-react';

interface CodeBlockProps {
  language: string;
  code: string;
}

function CodeBlock({ language, code }: CodeBlockProps) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard unavailable in restricted frame
    }
  };

  return (
    <div className="my-3 rounded-lg border border-[#1E293B] bg-[#090D12] overflow-hidden">
      <div className="flex items-center justify-between px-3.5 py-2 border-b border-[#1E293B] text-xs text-[#8B98A5]">
        <span className="font-mono">{language || 'texto'}</span>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1.5 text-[#94A3B8] hover:text-[#E6EDF3] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
        >
          {copied ? <Check className="w-3.5 h-3.5 text-[#16A34A]" /> : <Copy className="w-3.5 h-3.5" />}
          <span>{copied ? 'Copiado' : 'Copiar'}</span>
        </button>
      </div>
      <pre className="p-3.5 overflow-x-auto text-[13px] leading-relaxed font-mono text-[#E2E8F0]">
        <code>{code}</code>
      </pre>
    </div>
  );
}

function renderInline(text: string): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  const pattern = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let keyIdx = 0;

  while ((match = pattern.exec(text)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(text.slice(lastIndex, match.index));
    }
    const token = match[0];
    if (token.startsWith('**') && token.endsWith('**')) {
      nodes.push(
        <strong key={keyIdx++} className="font-semibold text-[#F8FAFC]">
          {token.slice(2, -2)}
        </strong>
      );
    } else if (token.startsWith('`') && token.endsWith('`')) {
      nodes.push(
        <code
          key={keyIdx++}
          className="px-1.5 py-0.5 rounded bg-[#161E29] border border-[#1E293B] font-mono text-[13px] text-[#7DD3FC]"
        >
          {token.slice(1, -1)}
        </code>
      );
    } else if (token.startsWith('*') && token.endsWith('*')) {
      nodes.push(
        <em key={keyIdx++} className="italic text-[#CBD5E1]">
          {token.slice(1, -1)}
        </em>
      );
    }
    lastIndex = pattern.lastIndex;
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }

  return nodes;
}

function renderTextSegment(segment: string, baseKey: string): React.ReactNode[] {
  const lines = segment.split('\n');
  const elements: React.ReactNode[] = [];
  let listItems: string[] = [];
  let orderedItems: string[] = [];

  const flushLists = (idx: number) => {
    if (listItems.length > 0) {
      elements.push(
        <ul key={`${baseKey}-ul-${idx}`} className="my-2.5 space-y-1.5 pl-5 list-disc text-[#CBD5E1]">
          {listItems.map((item, i) => (
            <li key={i} className="leading-relaxed">
              {renderInline(item)}
            </li>
          ))}
        </ul>
      );
      listItems = [];
    }
    if (orderedItems.length > 0) {
      elements.push(
        <ol key={`${baseKey}-ol-${idx}`} className="my-2.5 space-y-1.5 pl-5 list-decimal text-[#CBD5E1]">
          {orderedItems.map((item, i) => (
            <li key={i} className="leading-relaxed">
              {renderInline(item)}
            </li>
          ))}
        </ol>
      );
      orderedItems = [];
    }
  };

  lines.forEach((rawLine, idx) => {
    const line = rawLine.trim();
    if (!line) {
      flushLists(idx);
      return;
    }

    // Visual perception structured headers: [Observación], [Diagnóstico], [Acción recomendada]
    const perceptionMatch = line.match(
      /^\[?(Observación|Diagnóstico|Acción recomendada)\]?:?\s*(.*)$/i
    );
    if (perceptionMatch && line.startsWith('[')) {
      flushLists(idx);
      const label = perceptionMatch[1];
      const remainder = perceptionMatch[2];
      elements.push(
        <div key={`${baseKey}-perc-${idx}`} className="mt-4 first:mt-0 pt-3 first:pt-0 border-t first:border-t-0 border-[#1E293B]">
          <div className="font-display text-xs font-semibold tracking-wide text-[#38BDF8] mb-1">
            {label}
          </div>
          {remainder ? (
            <p className="text-[14.5px] leading-relaxed text-[#E2E8F0]">
              {renderInline(remainder)}
            </p>
          ) : null}
        </div>
      );
      return;
    }

    // Markdown headings
    const headingMatch = line.match(/^(#{1,3})\s+(.+)$/);
    if (headingMatch) {
      flushLists(idx);
      const level = headingMatch[1].length;
      const text = headingMatch[2];
      elements.push(
        <h4
          key={`${baseKey}-h-${idx}`}
          className={`font-display font-semibold text-[#F8FAFC] mt-4 mb-1.5 ${
            level === 1 ? 'text-base' : 'text-sm'
          }`}
        >
          {renderInline(text)}
        </h4>
      );
      return;
    }

    // Unordered list item
    const ulMatch = line.match(/^[-*•]\s+(.+)$/);
    if (ulMatch) {
      if (orderedItems.length > 0) flushLists(idx);
      listItems.push(ulMatch[1]);
      return;
    }

    // Ordered list item
    const olMatch = line.match(/^\d+\.\s+(.+)$/);
    if (olMatch) {
      if (listItems.length > 0) flushLists(idx);
      orderedItems.push(olMatch[1]);
      return;
    }

    flushLists(idx);
    elements.push(
      <p key={`${baseKey}-p-${idx}`} className="my-2 first:mt-0 last:mb-0 text-[14.5px] leading-relaxed text-[#E2E8F0]">
        {renderInline(line)}
      </p>
    );
  });

  flushLists(lines.length);
  return elements;
}

export function MarkdownRenderer({ content }: { content: string }) {
  const parts: React.ReactNode[] = [];
  const fenceRegex = /```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let blockIdx = 0;

  while ((match = fenceRegex.exec(content)) !== null) {
    if (match.index > lastIndex) {
      parts.push(...renderTextSegment(content.slice(lastIndex, match.index), `seg-${blockIdx++}`));
    }
    parts.push(
      <CodeBlock
        key={`code-${blockIdx++}`}
        language={match[1].trim()}
        code={match[2].replace(/\n$/, '')}
      />
    );
    lastIndex = fenceRegex.lastIndex;
  }

  if (lastIndex < content.length) {
    parts.push(...renderTextSegment(content.slice(lastIndex), `seg-${blockIdx++}`));
  }

  return <div className="space-y-1">{parts}</div>;
}
