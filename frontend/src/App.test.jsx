import { describe, expect, it, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import App from './App.jsx';
import { createDetectionJob, pollUntilDone } from './lib/api.js';
import { highlightStyle } from './lib/highlight.js';

vi.mock('./lib/api.js', () => ({
  createDetectionJob: vi.fn(),
  pollUntilDone: vi.fn(),
  MAX_TEXT_LENGTH: 50_000,
}));

const MOCK_RESULT = {
  aggregate_ai_probability: 0.82,
  confidence_label: 'high',
  input_length_chars: 63,
  segments: [
    {
      start_index: 0,
      end_index: 36,
      text: 'Humans write with natural variation.',
      ai_probability: 0.2,
      signal_breakdown: { classifier: 0.1, statistical: 0.3, linguistic: 0.2 },
    },
    {
      start_index: 36,
      end_index: 63,
      text: 'Machines sound too uniform.',
      ai_probability: 0.9,
      signal_breakdown: {
        classifier: 0.99,
        statistical: 0.8,
        linguistic: 0.7,
      },
    },
  ],
};

function mockCompletedJob() {
  createDetectionJob.mockResolvedValue({ job_id: 'j1', status: 'pending' });
  pollUntilDone.mockReturnValue({
    promise: Promise.resolve({ status: 'completed', result: MOCK_RESULT }),
    cancel: vi.fn(),
  });
}

// jsdom normalizes "rgba(…, 0.180)" to "rgba(…, 0.18)", so compare numbers.
function parseRgba(value) {
  const [, r, g, b, a] = value.match(/rgba\((\d+),\s*(\d+),\s*(\d+),\s*([\d.]+)\)/);
  return { r: Number(r), g: Number(g), b: Number(b), a: Number(a) };
}

beforeEach(() => {
  vi.clearAllMocks();
});

describe('character limit enforcement', () => {
  it('disables submit for empty and whitespace-only input', () => {
    render(<App />);
    expect(screen.getByRole('button', { name: 'Enter some text' })).toBeDisabled();

    fireEvent.change(screen.getByLabelText('Text to analyze'), {
      target: { value: '   \n  ' },
    });
    expect(screen.getByRole('button', { name: 'Enter some text' })).toBeDisabled();
  });

  it('disables submit past 50,000 chars and shows the over-limit message', () => {
    render(<App />);
    const textarea = screen.getByLabelText('Text to analyze');

    fireEvent.change(textarea, { target: { value: 'a'.repeat(50_001) } });

    expect(screen.getByTestId('char-counter')).toHaveTextContent('50,001 / 50,000');
    expect(
      screen.getByRole('button', { name: 'Over the character limit' }),
    ).toBeDisabled();
    expect(screen.getByRole('alert')).toHaveTextContent('over the');
  });

  it('enables submit for valid text exactly at the limit', () => {
    render(<App />);
    fireEvent.change(screen.getByLabelText('Text to analyze'), {
      target: { value: 'a'.repeat(50_000) },
    });
    expect(screen.getByRole('button', { name: 'Analyze' })).toBeEnabled();
  });
});

describe('rendering results', () => {
  it('shows aggregate, highlights segments, and reveals the breakdown on click', async () => {
    mockCompletedJob();
    const user = userEvent.setup();
    render(<App pollIntervalMs={5} pollTimeoutMs={1000} />);

    await user.type(
      screen.getByLabelText('Text to analyze'),
      'Sample text to analyze here.',
    );
    await user.click(screen.getByRole('button', { name: 'Analyze' }));

    // Aggregate + label
    expect(await screen.findByText('82.0%')).toBeInTheDocument();
    expect(screen.getByText('high confidence')).toBeInTheDocument();

    // Full text is the contiguous concatenation of the segment slices.
    const highlighted = screen.getByTestId('highlighted-text');
    expect(highlighted).toHaveTextContent(
      MOCK_RESULT.segments[0].text + MOCK_RESULT.segments[1].text,
    );

    // Each segment is styled by its own ai_probability.
    const segments = screen.getAllByTestId('segment');
    expect(segments).toHaveLength(2);
    expect(parseRgba(segments[0].style.backgroundColor)).toEqual(
      parseRgba(highlightStyle(0.2).backgroundColor),
    );
    expect(parseRgba(segments[1].style.backgroundColor)).toEqual(
      parseRgba(highlightStyle(0.9).backgroundColor),
    );

    // Persistent disclaimer is shown with the honest framing.
    expect(screen.getByTestId('disclaimer')).toHaveTextContent(
      'Probabilistic estimate',
    );

    // Click a segment to reveal its per-signal breakdown.
    await user.click(segments[1]);
    const panel = await screen.findByTestId('breakdown-panel');
    await waitFor(() => expect(panel).toHaveTextContent('Segment 2'));
    expect(panel).toHaveTextContent('Classifier (DeBERTa)');
    expect(panel).toHaveTextContent('99.0%');
    expect(panel).toHaveTextContent('80.0%');
  });
});

describe('failure modes', () => {
  it('shows the real error message from a failed job', async () => {
    createDetectionJob.mockResolvedValue({ job_id: 'j1', status: 'pending' });
    pollUntilDone.mockReturnValue({
      promise: Promise.resolve({
        status: 'failed',
        result: null,
        error: 'RuntimeError: CUDA out of memory (simulated)',
      }),
      cancel: vi.fn(),
    });

    const user = userEvent.setup();
    render(<App />);
    await user.type(screen.getByLabelText('Text to analyze'), 'some text here.');
    await user.click(screen.getByRole('button', { name: 'Analyze' }));

    const banner = await screen.findByTestId('error-banner');
    expect(banner).toHaveTextContent('Job j1… failed');
    expect(banner).toHaveTextContent('CUDA out of memory');
    expect(screen.getByRole('button', { name: 'Try again' })).toBeInTheDocument();
  });

  it('shows an actionable message when the POST itself fails', async () => {
    createDetectionJob.mockRejectedValue(
      new Error('Could not reach the API at http://localhost:8000.'),
    );

    const user = userEvent.setup();
    render(<App />);
    await user.type(screen.getByLabelText('Text to analyze'), 'some text here.');
    await user.click(screen.getByRole('button', { name: 'Analyze' }));

    const banner = await screen.findByTestId('error-banner');
    expect(banner).toHaveTextContent('Could not reach the API at http://localhost:8000.');
    expect(pollUntilDone).not.toHaveBeenCalled();
  });
});

describe('polling timeout', () => {
  it('surfaces a timeout instead of freezing the UI', async () => {
    createDetectionJob.mockResolvedValue({ job_id: 'j1', status: 'pending' });
    // Manually-rejected promise: the test rejects it only after the click has
    // been processed, so the App's catch handler is attached first and Vitest
    // never sees an unhandled rejection (a timer would fire too early).
    let rejectPoll;
    pollUntilDone.mockReturnValue({
      promise: new Promise((_, reject) => {
        rejectPoll = reject;
      }),
      cancel: vi.fn(),
    });

    const user = userEvent.setup();
    render(<App />);
    await user.type(screen.getByLabelText('Text to analyze'), 'some text here.');
    await user.click(screen.getByRole('button', { name: 'Analyze' }));
    rejectPoll(new Error('Job j1… did not finish within 90s. The backend may be busy.'));

    const banner = await screen.findByTestId('error-banner');
    expect(banner).toHaveTextContent('did not finish within 90s');
    // The UI offers an action, not a frozen spinner.
    expect(screen.getByRole('button', { name: 'Try again' })).toBeInTheDocument();
  });
});
