import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('./api', () => ({
  getBase: () => 'http://stewpid.test',
  authHeaders: (headers: Record<string, string>) => headers,
}));
vi.mock('./timezone', () => ({ timeZoneHeaders: () => ({}) }));

import { streamChat } from './sse';

describe('streamChat errors', () => {
  afterEach(() => vi.unstubAllGlobals());

  it('surfaces the backend detail when a request fails', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ detail: 'The model provider timed out.' }), {
          status: 504,
          headers: { 'Content-Type': 'application/json' },
        }),
      ),
    );

    const stream = streamChat({ model: 'auto/best-chat', messages: [], stream: true });
    await expect(stream.next()).rejects.toThrow('The model provider timed out.');
  });
});
