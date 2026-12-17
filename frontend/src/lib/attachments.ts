import type { ChatFileAttachment } from '../types';

export type AttachmentKind = 'image' | 'text' | 'document' | 'unsupported';

const IMAGE_EXTENSIONS = new Set([
  '.png',
  '.jpg',
  '.jpeg',
  '.gif',
  '.webp',
  '.bmp',
  '.svg',
  '.ico',
  '.tif',
  '.tiff',
]);

const DOCUMENT_EXTENSIONS = new Set(['.pdf', '.docx']);

const TEXT_EXTENSIONS = new Set([
  '.txt',
  '.log',
  '.md',
  '.markdown',
  '.csv',
  '.tsv',
  '.json',
  '.jsonl',
  '.yaml',
  '.yml',
  '.xml',
  '.html',
  '.htm',
  '.css',
  '.js',
  '.jsx',
  '.ts',
  '.tsx',
  '.py',
  '.java',
  '.c',
  '.cpp',
  '.h',
  '.hpp',
  '.rs',
  '.go',
  '.rb',
  '.php',
  '.sh',
  '.bash',
  '.zsh',
  '.bat',
  '.ps1',
  '.sql',
  '.ini',
  '.cfg',
  '.conf',
  '.toml',
  '.env',
  '.diff',
  '.patch',
  '.out',
  '.err',
]);

const TEXT_MIME_TYPES = new Set([
  'application/json',
  'application/xml',
  'application/javascript',
  'application/x-javascript',
  'application/typescript',
  'application/x-yaml',
  'application/yaml',
  'application/sql',
  'application/x-sh',
]);

export const MAX_TEXT_ATTACHMENT_CHARS = 150_000;

function getExtension(name: string): string {
  const dot = name.lastIndexOf('.');
  return dot >= 0 ? name.slice(dot).toLowerCase() : '';
}

export function classifyAttachmentFile(file: {
  name: string;
  type?: string;
}): AttachmentKind {
  const mime = (file.type || '').toLowerCase().split(';')[0].trim();
  const ext = getExtension(file.name || '');

  if (mime.startsWith('image/') || IMAGE_EXTENSIONS.has(ext)) {
    return 'image';
  }
  if (DOCUMENT_EXTENSIONS.has(ext)) {
    return 'document';
  }
  if (
    mime.startsWith('text/') ||
    TEXT_MIME_TYPES.has(mime) ||
    TEXT_EXTENSIONS.has(ext)
  ) {
    return 'text';
  }
  return 'unsupported';
}

export function truncateAttachmentText(
  text: string,
  maxChars: number = MAX_TEXT_ATTACHMENT_CHARS,
): { content: string; truncated: boolean } {
  if (text.length <= maxChars) {
    return { content: text, truncated: false };
  }
  return {
    content: `${text.slice(0, maxChars)}\n... [truncated after ${maxChars.toLocaleString()} characters]`,
    truncated: true,
  };
}

export function insertTextAtSelection(
  current: string,
  pasted: string,
  start?: number | null,
  end?: number | null,
): string {
  if (!pasted) return current;
  const selStart =
    typeof start === 'number' && start >= 0 && start <= current.length
      ? start
      : current.length;
  const selEnd =
    typeof end === 'number' && end >= selStart && end <= current.length
      ? end
      : selStart;
  return current.slice(0, selStart) + pasted + current.slice(selEnd);
}

export interface ClipboardLike {
  items?: ArrayLike<{
    kind?: string;
    type?: string;
    getAsFile?: () => File | null;
  }>;
  files?: ArrayLike<File>;
  getData?: (format: string) => string;
}

export function extractClipboardPayload(clipboard: ClipboardLike | null | undefined): {
  files: File[];
  text: string;
} {
  if (!clipboard) return { files: [], text: '' };
  const files: File[] = [];
  if (clipboard.items && clipboard.items.length > 0) {
    for (let i = 0; i < clipboard.items.length; i += 1) {
      const item = clipboard.items[i];
      if (item && item.kind === 'file' && typeof item.getAsFile === 'function') {
        const file = item.getAsFile();
        if (file) files.push(file);
      }
    }
  }
  if (files.length === 0 && clipboard.files && clipboard.files.length > 0) {
    for (let i = 0; i < clipboard.files.length; i += 1) {
      const file = clipboard.files[i];
      if (file) files.push(file);
    }
  }
  const text =
    typeof clipboard.getData === 'function'
      ? clipboard.getData('text/plain') || ''
      : '';
  return { files, text };
}

export function formatMessageWithAttachments(
  text: string,
  attachments?: ChatFileAttachment[],
): string {
  if (!attachments || attachments.length === 0) {
    return text;
  }
  const parts: string[] = [];
  if (text.trim()) {
    parts.push(text.trim());
  }
  for (const att of attachments) {
    if (att.kind === 'text' && att.content !== undefined) {
      parts.push(`[Attached file: ${att.name}]\n\`\`\`\n${att.content}\n\`\`\``);
    } else if (att.kind === 'document') {
      const chunksNote =
        typeof att.chunksAdded === 'number'
          ? ` (${att.chunksAdded} chunks indexed in knowledge base)`
          : '';
      parts.push(`[Attached document: ${att.name}${chunksNote}]`);
    }
  }
  return parts.join('\n\n');
}
