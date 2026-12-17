import type { ResearchEvent, SSEEvent } from '../types';
import { getBase, authHeaders } from './api';
import { timeZoneHeaders } from './timezone';

export interface ChatRequest {
  model: string;
  messages: Array<{ role: string; content: string | Array<Record<string, unknown>> }>;
  stream: true;
  temperature?: number;
  max_tokens?: number;
  request_id?: string;
}

export function getStewpidExecutionMode(): 'review' | 'auto' | 'turbo' {
  try {
    const mode = localStorage.getItem('stewpid-execution-mode');
    if (mode === 'review' || mode === 'auto' || mode === 'turbo') {
      return mode;
    }
  } catch {
    // Ignore storage access errors
  }
  return 'auto';
}

export function getStewpidDeviceId(): string {
  try {
    const k = 'stewpid-device-id';
    let id = localStorage.getItem(k);
    if (!id) {
      id = 'dev-' + Math.random().toString(36).slice(2, 10) + Date.now().toString(36);
      localStorage.setItem(k, id);
    }
    return id;
  } catch {
    return 'dev-browser';
  }
}

export async function cancelChatRequest(requestId: string): Promise<void> {
  if (!requestId) return;
  try {
    const base = getBase();
    await fetch(`${base}/v1/chat/cancel`, {
      method: 'POST',
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify({ request_id: requestId }),
    });
  } catch {
    // Best-effort cancellation
  }
}

async function fetchWithReconnect(
  url: string,
  init: RequestInit,
  signal?: AbortSignal,
): Promise<Response> {
  let lastErr: unknown;
  for (let attempt = 0; attempt < 3; attempt += 1) {
    try {
      return await fetch(url, init);
    } catch (err) {
      lastErr = err;
      if (signal?.aborted || (err instanceof DOMException && err.name === 'AbortError')) {
        throw err;
      }
      // Wait briefly and probe /health when recovering from backend restart
      await new Promise((r) => setTimeout(r, 600 * (attempt + 1)));
      if (signal?.aborted) throw err;
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error('Failed to fetch');
}

export async function* streamChat(
  request: ChatRequest,
  signal?: AbortSignal,
): AsyncGenerator<SSEEvent> {
  const base = getBase();
  const reqId = request.request_id || `req-${Date.now().toString(36)}`;
  const response = await fetchWithReconnect(
    `${base}/v1/chat/completions`,
    {
      method: 'POST',
      headers: authHeaders({
        'Content-Type': 'application/json',
        'X-Request-Id': reqId,
        'X-Stewpid-Device': getStewpidDeviceId(),
        'X-Stewpid-Execution-Mode': getStewpidExecutionMode(),
        ...timeZoneHeaders(),
      }),
      body: JSON.stringify(request),
      signal,
    },
    signal,
  );

  if (!response.ok) {
    let message = `Chat request failed: ${response.status}`;
    try {
      const body = await response.json();
      const detail = body?.detail || body?.error?.message;
      if (typeof detail === 'string' && detail.trim()) message = detail.trim();
    } catch {
      // Keep the status-based message for non-JSON proxy/server failures.
    }
    throw new Error(message);
  }

  const reader = response.body!.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let currentEvent: string | undefined;
  let completedCleanly = false;

  const processLines = function* (lines: string[]): Generator<SSEEvent | 'DONE'> {
    for (const rawLine of lines) {
      const line = rawLine.endsWith('\r') ? rawLine.slice(0, -1) : rawLine;
      if (line.startsWith('event: ')) {
        currentEvent = line.slice(7).trim();
      } else if (line.startsWith('data: ')) {
        const data = line.slice(6);
        if (data === '[DONE]') {
          yield 'DONE';
          return;
        }
        yield { event: currentEvent, data };
        currentEvent = undefined;
      } else if (line.trim() === '') {
        currentEvent = undefined;
      }
    }
  };

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        buffer += decoder.decode();
        if (buffer) {
          for (const ev of processLines(buffer.split('\n'))) {
            if (ev === 'DONE') {
              completedCleanly = true;
              return;
            }
            yield ev;
          }
        }
        completedCleanly = true;
        break;
      }

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';

      for (const ev of processLines(lines)) {
        if (ev === 'DONE') {
          completedCleanly = true;
          return;
        }
        yield ev;
      }
    }
  } finally {
    if (!completedCleanly) {
      await reader.cancel().catch(() => {});
    }
    reader.releaseLock();
  }
}

export async function* streamResearch(
  query: string,
  model?: string,
  signal?: AbortSignal,
): AsyncGenerator<ResearchEvent> {
  // /api/research is mounted at the server root — strip any trailing /v1
  // from the base so configurations like "http://host:8000/v1" still resolve.
  const base = getBase().replace(/\/v1\/?$/, '');
  const response = await fetch(`${base}/api/research`, {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ query, ...(model ? { model } : {}) }),
    signal,
  });

  if (!response.ok) {
    throw new Error(`Research request failed: ${response.status}`);
  }

  const reader = response.body!.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';

      for (const line of lines) {
        if (!line.startsWith('data: ')) continue;
        const data = line.slice(6);
        if (data === '[DONE]') return;
        try {
          const parsed = JSON.parse(data) as ResearchEvent;
          yield parsed;
          if (parsed.type === 'done') return;
        } catch {
          // skip malformed chunks
        }
      }
    }
  } finally {
    reader.releaseLock();
  }
}
