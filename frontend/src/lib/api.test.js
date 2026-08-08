import { afterEach, describe, expect, it, vi } from 'vitest';

import {
  createDetectionJob,
  getJobStatus,
  pollUntilDone,
  MAX_TEXT_LENGTH,
} from './api.js';

function mockFetchOnce(status, body) {
  vi.stubGlobal(
    'fetch',
    vi.fn().mockResolvedValue(
      new Response(JSON.stringify(body), {
        status,
        headers: { 'Content-Type': 'application/json' },
      }),
    ),
  );
}

function mockFetchSequence(...calls) {
  vi.stubGlobal(
    'fetch',
    vi
      .fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify(calls[0].body), { status: calls[0].status }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify(calls[1].body), { status: calls[1].status }),
      ),
  );
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('createDetectionJob', () => {
  it('POSTs the text and returns the created job', async () => {
    mockFetchOnce(202, { job_id: 'job-123', status: 'pending' });
    const job = await createDetectionJob('hello world');
    expect(job).toEqual({ job_id: 'job-123', status: 'pending' });
    expect(fetch).toHaveBeenCalledWith(
      'http://localhost:8000/detect',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({ text: 'hello world' }),
      }),
    );
  });

  it('surfaces a string detail from a 4xx error', async () => {
    mockFetchOnce(422, { detail: 'text must not be empty' });
    await expect(createDetectionJob('')).rejects.toThrow('text must not be empty');
  });

  it('surfaces pydantic-style list details from a 422', async () => {
    mockFetchOnce(422, {
      detail: [{ loc: ['body', 'text'], msg: 'value too long', type: 'value_error' }],
    });
    await expect(
      createDetectionJob('x'.repeat(MAX_TEXT_LENGTH + 1)),
    ).rejects.toThrow('body.text: value too long');
  });

  it('gives an actionable message when the network is unreachable', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')));
    await expect(createDetectionJob('hi')).rejects.toThrow(/Could not reach the API/);
  });
});

describe('getJobStatus', () => {
  it('returns the job status', async () => {
    mockFetchOnce(200, { job_id: 'j', status: 'running', result: null, error: null });
    const status = await getJobStatus('j');
    expect(status.status).toBe('running');
  });

  it('explains a 404 (job store is in-memory)', async () => {
    mockFetchOnce(404, { detail: 'job gone not found' });
    await expect(getJobStatus('gone')).rejects.toThrow(/in memory only/);
  });
});

describe('pollUntilDone', () => {
  it('resolves with the completed status', async () => {
    mockFetchSequence(
      { status: 200, body: { job_id: 'j', status: 'running', result: null, error: null } },
      { status: 200, body: { job_id: 'j', status: 'completed', result: { ok: true }, error: null } },
    );
    const { promise } = pollUntilDone('j', { intervalMs: 5, timeoutMs: 1000 });
    const status = await promise;
    expect(status.status).toBe('completed');
    expect(status.result).toEqual({ ok: true });
  });

  it('resolves with the failed status and its error', async () => {
    mockFetchOnce(200, {
      job_id: 'j',
      status: 'failed',
      result: null,
      error: 'CUDA out of memory',
    });
    const { promise } = pollUntilDone('j', { intervalMs: 5, timeoutMs: 1000 });
    const status = await promise;
    expect(status.status).toBe('failed');
    expect(status.error).toBe('CUDA out of memory');
  });

  it('rejects when the job stays running past the timeout', async () => {
    // The same running status must be returned on every poll, so each call
    // needs a fresh, unconsumed Response body.
    vi.stubGlobal(
      'fetch',
      vi.fn(() =>
        Promise.resolve(
          new Response(
            JSON.stringify({ job_id: 'j', status: 'running', result: null, error: null }),
            { status: 200 },
          ),
        ),
      ),
    );
    const { promise } = pollUntilDone('j', { intervalMs: 5, timeoutMs: 50 });
    await expect(promise).rejects.toThrow(/did not finish within 0s/);
  });

  it('rejects on a network error while polling', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('socket hang up')));
    const { promise } = pollUntilDone('j', { intervalMs: 5, timeoutMs: 1000 });
    await expect(promise).rejects.toThrow(/Connection lost/);
  });
});
