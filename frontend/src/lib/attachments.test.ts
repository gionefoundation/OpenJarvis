import { describe, expect, it } from 'vitest';
import {
  classifyAttachmentFile,
  extractClipboardPayload,
  formatMessageWithAttachments,
  insertTextAtSelection,
  truncateAttachmentText,
} from './attachments';

describe('classifyAttachmentFile', () => {
  it('classifies images by MIME type or extension', () => {
    expect(classifyAttachmentFile({ name: 'shot.png', type: 'image/png' })).toBe('image');
    expect(classifyAttachmentFile({ name: 'photo.webp', type: '' })).toBe('image');
  });

  it('classifies text, log, and code files', () => {
    expect(classifyAttachmentFile({ name: 'server.log', type: '' })).toBe('text');
    expect(classifyAttachmentFile({ name: 'chat.txt', type: 'text/plain' })).toBe('text');
    expect(classifyAttachmentFile({ name: 'payload.json', type: 'application/json' })).toBe('text');
    expect(classifyAttachmentFile({ name: 'app.tsx', type: '' })).toBe('text');
  });

  it('classifies PDF and DOCX as backend documents', () => {
    expect(classifyAttachmentFile({ name: 'spec.pdf', type: 'application/pdf' })).toBe('document');
    expect(classifyAttachmentFile({ name: 'notes.docx', type: '' })).toBe('document');
  });

  it('marks unknown binaries as unsupported', () => {
    expect(classifyAttachmentFile({ name: 'archive.zip', type: 'application/zip' })).toBe('unsupported');
  });
});

describe('extractClipboardPayload', () => {
  it('preserves pasted text alongside image/file items', () => {
    const fakeFile = new File(['hello'], 'clip.png', { type: 'image/png' });
    const payload = extractClipboardPayload({
      items: [
        { kind: 'string', type: 'text/plain', getAsFile: () => null },
        { kind: 'file', type: 'image/png', getAsFile: () => fakeFile },
      ],
      getData: (fmt) => (fmt === 'text/plain' ? '[12:01] Alice: error in log' : ''),
    });

    expect(payload.files).toEqual([fakeFile]);
    expect(payload.text).toBe('[12:01] Alice: error in log');
  });

  it('collects non-image files (e.g. .log) from clipboard', () => {
    const logFile = new File(['ERR 500'], 'app.log', { type: 'text/plain' });
    const payload = extractClipboardPayload({
      items: [{ kind: 'file', type: 'text/plain', getAsFile: () => logFile }],
      getData: () => '',
    });

    expect(payload.files).toEqual([logFile]);
    expect(payload.text).toBe('');
  });
});

describe('insertTextAtSelection', () => {
  it('inserts pasted text at the active cursor range', () => {
    expect(insertTextAtSelection('hello world', 'pasted ', 6, 6)).toBe('hello pasted world');
    expect(insertTextAtSelection('hello world', 'there', 6, 11)).toBe('hello there');
    expect(insertTextAtSelection('abc', 'def')).toBe('abcdef');
  });
});

describe('truncateAttachmentText', () => {
  it('leaves short text untouched and truncates oversized logs', () => {
    expect(truncateAttachmentText('short log', 100)).toEqual({
      content: 'short log',
      truncated: false,
    });
    const res = truncateAttachmentText('a'.repeat(20), 10);
    expect(res.truncated).toBe(true);
    expect(res.content.startsWith('aaaaaaaaaa\n... [truncated after 10 characters]')).toBe(true);
  });
});

describe('formatMessageWithAttachments', () => {
  it('includes text file contents and indexed document summaries', () => {
    const formatted = formatMessageWithAttachments('Check this log', [
      { name: 'app.log', kind: 'text', content: 'ERROR: connection refused' },
      { name: 'report.pdf', kind: 'document', chunksAdded: 4 },
    ]);

    expect(formatted).toContain('Check this log');
    expect(formatted).toContain('[Attached file: app.log]\n```\nERROR: connection refused\n```');
    expect(formatted).toContain('[Attached document: report.pdf (4 chunks indexed in knowledge base)]');
  });
});
