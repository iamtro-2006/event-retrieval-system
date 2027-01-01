import { serializeSubmissionItem } from "./submissionAPI.js";

const NGROK_HEADER = { "ngrok-skip-browser-warning": "true" };

export function getGodModeEndpoint() {
  return String(
    import.meta.env.VITE_GODMODE_ENDPOINT ||
    import.meta.env.VITE_SOCKET_URL ||
    import.meta.env.VITE_API_BASE_URL ||
    ""
  ).replace(/\/+$/, "");
}

export function godModeSocketUrl(endpoint, evaluationId) {
  const base = endpoint.replace(/^http:/, "ws:").replace(/^https:/, "wss:");
  return `${base}/ws?evaluation_id=${encodeURIComponent(evaluationId)}`;
}

export async function submitDresViaGodMode({ endpoint, dresUrl, sessionId, evaluationId, expectedTaskName, expectedTaskType, task, items, answer }) {
  const response = await fetch(`${endpoint}/api/godmode/submit`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...NGROK_HEADER },
    body: JSON.stringify({
      dres_url: dresUrl,
      session_id: sessionId,
      evaluation_id: evaluationId,
      expected_task_name: expectedTaskName,
      expected_task_type: expectedTaskType,
      task,
      items: items.map(serializeSubmissionItem),
      answer: answer || null,
      result: items[0] || {},
    }),
  });
  if (!response.ok) throw new Error((await response.text()) || "God Mode submission failed");
  return response.json();
}

export function adaptGodModeResult(item, baseResults, fallbackMode) {
  const firstSeq = (baseResults || []).find(
    (row) => Array.isArray(row?.matched_sequence) && row.matched_sequence.length > 0
  );
  if (!firstSeq || (Array.isArray(item?.matched_sequence) && item.matched_sequence.length > 0)) {
    return item;
  }
  const targetMode = firstSeq.search_mode || fallbackMode || "temporal";
  const ts = Number(item.timestamp ?? item.temporal?.start_time ?? 0);
  const frameId = Number(item.frame_id ?? 0);
  return {
    ...item,
    search_mode: targetMode,
    temporal: {
      ...(item.temporal || {}),
      start_time: ts,
      end_time: ts,
    },
    matched_sequence: [
      {
        video_id: item.video_id,
        frame_id: frameId,
        keyframe_id: frameId,
        frame_name: item.frame_name || `${String(frameId).padStart(6, "0")}.jpg`,
        image_url: item.image_url,
        video_url: item.video_url,
        timestamp: ts,
        timestamp_sec: ts,
        score: item.similarity ?? 1.0,
        similarity: item.similarity ?? 1.0,
        search_mode: targetMode,
      },
    ],
  };
}
