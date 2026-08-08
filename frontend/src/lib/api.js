// Thin client for the backend's async job API. All fetch calls live here so
// the UI components only deal with application shapes (job id, job status,
// DetectResponse), and so the two-step POST-then-poll flow is testable.

const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000"
).replace(/\/+$/, "");

export const POLL_INTERVAL_MS = 2000;
export const POLL_TIMEOUT_MS = 90_000;

export const MAX_TEXT_LENGTH = 50_000;

export function jobUrl(jobId) {
  return `${API_BASE_URL}/detect/${jobId}`;
}

function extractMessage(payload, fallback) {
  // FastAPI detail can be a string ("job ... not found") or a list of
  // validation errors ({loc, msg, type} objects). Surface either.
  if (payload && typeof payload.detail === "string") return payload.detail;
  if (Array.isArray(payload?.detail) && payload.detail.length > 0) {
    const first = payload.detail[0];
    const where = Array.isArray(first?.loc) ? first.loc.join(".") : "request";
    return `${where}: ${first.msg}`;
  }
  return fallback;
}

/** POST /detect, returning the JobCreatedResponse {job_id, status}. */
export async function createDetectionJob(text) {
  let res;
  try {
    res = await fetch(`${API_BASE_URL}/detect`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
  } catch {
    throw new Error(
      `Could not reach the API at ${API_BASE_URL}. ` +
        "Is the backend running? (start it with `uvicorn app.main:app --port 8000`)",
    );
  }
  if (!res.ok) {
    let payload = null;
    try {
      payload = await res.json();
    } catch {
      /* non-JSON error body */
    }
    throw new Error(extractMessage(payload, `Request failed with HTTP ${res.status}.`));
  }
  return res.json();
}

/** GET /detect/{job_id}, returning JobStatusResponse. */
export async function getJobStatus(jobId) {
  let res;
  try {
    res = await fetch(jobUrl(jobId));
  } catch {
    throw new Error(
      "Connection lost while checking job status. " +
        "The backend may have stopped — verify it is still running and try again.",
    );
  }
  if (res.status === 404) {
    throw new Error(
      `Job ${jobId.slice(0, 8)}… no longer exists — the server may have restarted ` +
        "(jobs are stored in memory only).",
    );
  }
  if (!res.ok) {
    throw new Error(`Failed to fetch job status (HTTP ${res.status}).`);
  }
  return res.json();
}

/**
 * Poll a job until it reaches a terminal state (completed | failed).
 *
 * Returns `{ promise, cancel }`. `cancel()` stops the loop (use on unmount).
 * The promise resolves with the terminal JobStatusResponse and rejects on
 * network error, an unexpected 404, or if the job exceeds `timeoutMs`.
 */
export function pollUntilDone(
  jobId,
  { intervalMs = POLL_INTERVAL_MS, timeoutMs = POLL_TIMEOUT_MS, onUpdate } = {},
) {
  let cancelled = false;
  let timer = null;
  const promise = new Promise((resolve, reject) => {
    const deadline = Date.now() + timeoutMs;
    const poll = async () => {
      if (cancelled) return;
      if (Date.now() > deadline) {
        reject(
          new Error(
            `Job ${jobId.slice(0, 8)}… did not finish within ${Math.round(
              timeoutMs / 1000,
            )}s. ` +
              "The backend may be busy (the first request after a restart loads the models), " +
              "or a worker is stuck. Check the server logs, then try again.",
          ),
        );
        return;
      }
      let status;
      try {
        status = await getJobStatus(jobId);
      } catch (err) {
        reject(err);
        return;
      }
      if (onUpdate) onUpdate(status);
      if (status.status === "completed" || status.status === "failed") {
        resolve(status);
      } else {
        timer = setTimeout(poll, intervalMs);
      }
    };
    poll();
  });
  return {
    promise,
    cancel: () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    },
  };
}
