import type { AppConfig } from "@/lib/config";
import { ErrorType, RAGError, isRetryableStatus, isTimeoutError, sleep } from "@/lib/errors";

export const MAX_AUDIO_BYTES = 25 * 1024 * 1024;

export async function transcribeAudio(audioFile: File, config: AppConfig): Promise<string> {
  if (!config.groqApiKey) {
    throw new RAGError(ErrorType.CONFIG_ERROR, "GROQ_API_KEY is not configured.", 500);
  }
  if (audioFile.size === 0) {
    throw new RAGError(ErrorType.STT_FAIL, "Uploaded audio file is empty.", 400);
  }
  if (audioFile.size > MAX_AUDIO_BYTES) {
    throw new RAGError(ErrorType.STT_FAIL, "Audio file exceeds 25 MB limit.", 413);
  }

  const buffer = await audioFile.arrayBuffer();
  const filename = audioFile.name || "audio.webm";
  const contentType = audioFile.type || "audio/webm";

  for (let attempt = 0; attempt < 2; attempt++) {
    try {
      const form = new FormData();
      form.append("file", new Blob([buffer], { type: contentType }), filename);
      form.append("model", config.groqSttModel);

      const response = await fetch(config.groqSttUrl, {
        method: "POST",
        headers: {
          Authorization: `Bearer ${config.groqApiKey}`,
        },
        body: form,
        signal: AbortSignal.timeout(config.sttTimeoutMs),
      });

      if (isRetryableStatus(response.status) && attempt === 0) {
        await sleep(250);
        continue;
      }

      if (!response.ok) {
        const body = (await response.text()).slice(0, 240);
        throw new RAGError(
          ErrorType.STT_FAIL,
          `STT HTTP ${response.status}: ${body}`,
          502,
        );
      }

      const data = (await response.json()) as { text?: string };
      const transcript = (data.text ?? "").trim();
      if (!transcript) {
        throw new RAGError(
          ErrorType.STT_FAIL,
          "Whisper returned an empty transcript.",
          422,
        );
      }
      return transcript;
    } catch (err: unknown) {
      if (err instanceof RAGError) throw err;
      if (isTimeoutError(err)) {
        if (attempt === 0) {
          await sleep(250);
          continue;
        }
        throw new RAGError(ErrorType.STT_FAIL, "STT request timed out.", 504);
      }
      const message = err instanceof Error ? err.message : String(err);
      throw new RAGError(ErrorType.STT_FAIL, `STT failed: ${message}`, 502);
    }
  }

  throw new RAGError(ErrorType.STT_FAIL, "STT failed after retry.", 502);
}
