import type {
  HealthStatus,
  LanguageItem,
  StreamEvent,
  TranslateRequest,
} from "../types/translate";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

export async function fetchHealth(): Promise<HealthStatus> {
  const res = await fetch(`${API_BASE}/api/health`);
  if (!res.ok) {
    throw new Error(`Health check failed (${res.status})`);
  }
  return (await res.json()) as HealthStatus;
}

export async function fetchLanguages(): Promise<LanguageItem[]> {
  const res = await fetch(`${API_BASE}/api/languages`);
  if (!res.ok) {
    throw new Error(`Failed to fetch languages (${res.status})`);
  }
  return (await res.json()) as LanguageItem[];
}

export async function streamTranslate(
  payload: TranslateRequest,
  onToken: (token: string) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`${API_BASE}/api/translate/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });

  if (!res.ok || !res.body) {
    const detail = await res.text().catch(() => "");
    throw new Error(detail || `Translation request failed (${res.status})`);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line.startsWith("data:")) continue;
      const jsonText = line.slice(5).trim();
      if (!jsonText) continue;

      const event = JSON.parse(jsonText) as StreamEvent;
      if (event.type === "token") {
        onToken(event.text);
      } else if (event.type === "error") {
        throw new Error(event.message);
      } else if (event.type === "done") {
        return;
      }
    }
  }
}
