"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import type { HealthResponse, HistoryEntry, RAGResponse, RAGTimings } from "@/lib/schemas";

const SAMPLE_QUESTIONS = [
  "What do food scientists use to study food?",
  "What are the symptoms of Meniere's disease?",
  "What is a histogram chart?",
  "बच्चा किस उम्र में अकेले घर पर हो सकता है",
  "बैटरी क्या है और यह कैसे काम करती है",
  "इन्सेलबर्ग भूगोल परिभाषा",
];

function formatDuration(seconds: number): string {
  const mins = Math.floor(seconds / 60);
  const secs = seconds % 60;
  return `${mins}:${secs.toString().padStart(2, "0")}`;
}

function formatTimings(timings: Partial<RAGTimings>): string {
  const parts: string[] = [];
  const keys: Array<keyof RAGTimings> = ["stt", "embed", "retrieve", "generate", "total"];
  for (const key of keys) {
    const val = timings[key];
    if (typeof val === "number" && Number.isFinite(val)) {
      parts.push(`${key} ${Math.round(val)}ms`);
    }
  }
  return parts.join(" / ");
}

function pickAudioMimeType(): string {
  if (typeof MediaRecorder === "undefined") return "";
  const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg;codecs=opus"];
  for (const mime of candidates) {
    if (MediaRecorder.isTypeSupported(mime)) {
      return mime;
    }
  }
  return "";
}

function mimeToExtension(mimeType: string): string {
  if (mimeType.includes("mp4")) return "mp4";
  if (mimeType.includes("ogg")) return "ogg";
  return "webm";
}

export function VoiceRagClient() {
  const [queryText, setQueryText] = useState("");
  const [loading, setLoading] = useState(false);
  const [recording, setRecording] = useState(false);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [result, setResult] = useState<RAGResponse | null>(null);
  const [uiError, setUiError] = useState<string | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [history, setHistory] = useState<HistoryEntry[]>([]);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const cancelRecordingRef = useRef(false);
  const timerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const loadHistory = useCallback(async () => {
    try {
      const resp = await fetch("/api/history?limit=8", { cache: "no-store" });
      if (!resp.ok) return;
      const data = (await resp.json()) as { entries?: HistoryEntry[] };
      if (Array.isArray(data.entries)) {
        setHistory(data.entries);
      }
    } catch {
      // Ignore history load failures in UI so querying remains unaffected.
    }
  }, []);

  useEffect(() => {
    let active = true;
    fetch("/api/health", { cache: "no-store" })
      .then((res) => (res.ok ? (res.json() as Promise<HealthResponse>) : null))
      .then((data) => {
        if (active && data) {
          setHealth(data);
          if (data.history_enabled) {
            void loadHistory();
          }
        }
      })
      .catch(() => {
        // Keep header quiet if health endpoint is unreachable.
      });

    return () => {
      active = false;
      if (timerRef.current) clearInterval(timerRef.current);
      if (streamRef.current) {
        for (const track of streamRef.current.getTracks()) track.stop();
      }
    };
  }, [loadHistory]);

  const stopStream = () => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) track.stop();
      streamRef.current = null;
    }
    mediaRecorderRef.current = null;
    setRecording(false);
    setElapsedSeconds(0);
  };

  const submitRequest = useCallback(
    async (options: { text?: string; audioBlob?: Blob; mimeType?: string }) => {
      setLoading(true);
      setUiError(null);
      try {
        let response: Response;
        if (options.audioBlob) {
          const form = new FormData();
          const mime = options.mimeType || options.audioBlob.type || "audio/webm";
          const ext = mimeToExtension(mime);
          form.append("audio", new File([options.audioBlob], `query.${ext}`, { type: mime }));
          response = await fetch("/api/rag", { method: "POST", body: form });
        } else {
          response = await fetch("/api/rag", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ query_text: options.text || "" }),
          });
        }

        const data = (await response.json()) as RAGResponse;
        setResult(data);
        if (data.transcript) {
          setQueryText(data.transcript);
        }
        if (health?.history_enabled) {
          void loadHistory();
        }
      } catch (err: unknown) {
        setUiError(err instanceof Error ? err.message : "Request failed.");
      } finally {
        setLoading(false);
      }
    },
    [health?.history_enabled, loadHistory],
  );

  const handleTextSubmit = async (event?: React.FormEvent) => {
    event?.preventDefault();
    const cleaned = queryText.trim();
    if (!cleaned || loading || recording) return;
    await submitRequest({ text: cleaned });
  };

  const startRecording = async () => {
    setUiError(null);
    if (typeof navigator === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      setUiError("Audio recording is not supported in this browser.");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mimeType = pickAudioMimeType();
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);

      chunksRef.current = [];
      cancelRecordingRef.current = false;
      streamRef.current = stream;
      mediaRecorderRef.current = recorder;

      recorder.ondataavailable = (ev: BlobEvent) => {
        if (ev.data.size > 0) chunksRef.current.push(ev.data);
      };

      recorder.onstop = () => {
        const wasCancelled = cancelRecordingRef.current;
        const resolvedMime = recorder.mimeType || mimeType || "audio/webm";
        const recordedBlob = new Blob(chunksRef.current, { type: resolvedMime });
        chunksRef.current = [];
        stopStream();

        if (!wasCancelled && recordedBlob.size > 0) {
          void submitRequest({ audioBlob: recordedBlob, mimeType: resolvedMime });
        }
      };

      recorder.start();
      setRecording(true);
      setElapsedSeconds(0);
      timerRef.current = setInterval(() => {
        setElapsedSeconds((prev) => prev + 1);
      }, 1000);
    } catch {
      stopStream();
      setUiError("Microphone access denied or unavailable.");
    }
  };

  const stopRecording = (cancel = false) => {
    cancelRecordingRef.current = cancel;
    const recorder = mediaRecorderRef.current;
    if (recorder && recorder.state !== "inactive") {
      recorder.stop();
    } else {
      stopStream();
    }
  };

  const citedSet = new Set(result?.cited_ids ?? []);
  const statusLabel = result
    ? result.refused
      ? "Refused"
      : result.error
        ? "Error"
        : "Answered"
    : null;

  return (
    <div className="space-y-10">
      <header className="space-y-2">
        <div className="flex items-baseline justify-between gap-4">
          <h1 className="text-2xl font-semibold tracking-tight">Voice RAG</h1>
          {health && (
            <span
              className="text-xs"
              style={{ color: health.status === "ok" ? "var(--muted)" : "var(--danger)" }}
            >
              {health.status === "ok" ? "ready" : `missing: ${health.missing.join(", ")}`}
            </span>
          )}
        </div>
        <p className="text-sm" style={{ color: "var(--muted)" }}>
          Ask in Hindi or English over indexed MSMARCO-XI passages.
        </p>
      </header>

      <form onSubmit={handleTextSubmit} className="space-y-3">
        <textarea
          value={queryText}
          onChange={(e) => setQueryText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              void handleTextSubmit();
            }
          }}
          rows={3}
          placeholder="Ask a question..."
          disabled={loading || recording}
          className="w-full resize-none rounded-md border px-3.5 py-2.5 text-sm leading-relaxed outline-none transition focus:border-[var(--fg)] disabled:opacity-60"
          style={{
            backgroundColor: "var(--surface)",
            borderColor: "var(--border)",
            color: "var(--fg)",
          }}
        />

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="submit"
            disabled={loading || recording || !queryText.trim()}
            className="cursor-pointer rounded-md px-4 py-2 text-sm font-medium transition disabled:cursor-not-allowed disabled:opacity-40"
            style={{
              backgroundColor: "var(--accent)",
              color: "var(--accent-fg)",
            }}
          >
            {loading ? "Working..." : "Ask"}
          </button>

          {!recording ? (
            <button
              type="button"
              onClick={() => void startRecording()}
              disabled={loading}
              className="cursor-pointer rounded-md border px-4 py-2 text-sm transition disabled:cursor-not-allowed disabled:opacity-40"
              style={{
                borderColor: "var(--border)",
                backgroundColor: "var(--surface)",
                color: "var(--fg)",
              }}
            >
              Record
            </button>
          ) : (
            <>
              <button
                type="button"
                onClick={() => stopRecording(false)}
                className="cursor-pointer rounded-md border px-4 py-2 text-sm font-medium"
                style={{
                  borderColor: "var(--danger-border)",
                  backgroundColor: "var(--danger-bg)",
                  color: "var(--danger)",
                }}
              >
                Stop ({formatDuration(elapsedSeconds)})
              </button>
              <button
                type="button"
                onClick={() => stopRecording(true)}
                className="cursor-pointer px-3 py-2 text-sm"
                style={{ color: "var(--muted)" }}
              >
                Cancel
              </button>
            </>
          )}
        </div>

        <div className="space-y-1.5 pt-1">
          <p className="text-xs" style={{ color: "var(--muted)" }}>
            Sample questions
          </p>
          <div className="flex flex-wrap gap-1.5">
            {SAMPLE_QUESTIONS.map((sample) => (
              <button
                key={sample}
                type="button"
                disabled={loading || recording}
                onClick={() => {
                  setQueryText(sample);
                  void submitRequest({ text: sample });
                }}
                className="cursor-pointer rounded-md border px-2.5 py-1 text-left text-xs transition hover:border-[var(--fg)] disabled:cursor-not-allowed disabled:opacity-40"
                style={{
                  borderColor: "var(--border)",
                  backgroundColor: "var(--surface)",
                  color: "var(--fg)",
                }}
              >
                {sample}
              </button>
            ))}
          </div>
        </div>
      </form>

      {uiError && (
        <div
          className="rounded-md border px-4 py-3 text-sm"
          style={{
            borderColor: "var(--danger-border)",
            backgroundColor: "var(--danger-bg)",
            color: "var(--danger)",
          }}
        >
          {uiError}
        </div>
      )}

      {result && (
        <section className="space-y-5 border-t pt-6" style={{ borderColor: "var(--border)" }}>
          <div className="flex flex-wrap items-baseline justify-between gap-2 text-xs">
            <span
              className="font-medium"
              style={{ color: result.refused || result.error ? "var(--danger)" : "var(--fg)" }}
            >
              {statusLabel}
              {result.error ? ` (${result.error})` : ""}
            </span>
            <span style={{ color: "var(--muted)" }}>{formatTimings(result.timings)}</span>
          </div>

          {result.transcript && (
            <p className="text-xs leading-relaxed" style={{ color: "var(--muted)" }}>
              Transcript: {result.transcript}
            </p>
          )}

          <p className="whitespace-pre-wrap text-[15px] leading-7">{result.answer}</p>

          {result.passages.length > 0 && (
            <details open={result.cited_ids.length > 0} className="pt-2">
              <summary
                className="cursor-pointer select-none text-xs font-medium"
                style={{ color: "var(--muted)" }}
              >
                Sources ({result.passages.length})
              </summary>
              <ul className="mt-3 space-y-2.5">
                {result.passages.map((passage) => {
                  const isCited = citedSet.has(passage.passage_id);
                  return (
                    <li
                      key={passage.passage_id}
                      className="rounded-md border px-3.5 py-2.5 text-xs leading-relaxed"
                      style={{
                        borderColor: isCited ? "var(--fg)" : "var(--border)",
                        backgroundColor: "var(--surface)",
                      }}
                    >
                      <div
                        className="mb-1 flex items-center justify-between gap-2"
                        style={{ color: "var(--muted)" }}
                      >
                        <span>
                          Passage ID {passage.passage_id}
                          {isCited ? " (cited)" : ""}
                        </span>
                        <span>score {passage.score.toFixed(3)}</span>
                      </div>
                      <p style={{ color: "var(--fg)" }}>{passage.content}</p>
                    </li>
                  );
                })}
              </ul>
            </details>
          )}
        </section>
      )}

      {history.length > 0 && (
        <section className="space-y-3 border-t pt-6" style={{ borderColor: "var(--border)" }}>
          <h2 className="text-xs font-medium" style={{ color: "var(--muted)" }}>
            Recent queries
          </h2>
          <ul className="space-y-2">
            {history.map((item) => (
              <li
                key={item.id}
                className="border-b pb-2 text-xs last:border-b-0"
                style={{ borderColor: "var(--border)" }}
              >
                <button
                  type="button"
                  onClick={() => setQueryText(item.query_text)}
                  className="cursor-pointer text-left hover:underline"
                  style={{ color: "var(--fg)" }}
                >
                  {item.query_text}
                </button>
                <p className="mt-0.5 line-clamp-1" style={{ color: "var(--muted)" }}>
                  {item.refused ? `Refused: ${item.answer}` : item.answer}
                </p>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
