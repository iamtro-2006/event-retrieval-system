"""Answer-only context after the host finishes plans the planner left queued."""

import json


class SearchAnswerTools:
    """No tools or images: explain the actual completed turn without searching again."""

    is_answer_only = True
    max_calls = calls = 0
    max_workers = 1
    turn_timeout = 120
    known_ids = frozenset()
    displayed = input_images = ()

    def __init__(self, source, request, entries):
        self.dataset, self.video_ids = source.dataset, source.video_ids
        self.reasoning_effort = getattr(source, "reasoning_effort", None)
        self.preferred_search_mode = getattr(
            source, "preferred_search_mode", "semantic"
        )
        self.instructions = source.instructions + (
            "\nThis is the answer-only phase after the host finished the queued plans. "
            "Do not register, execute or suggest more searches in this turn. No tools are available. "
            "Reply in 2-4 short Vietnamese sentences: explain the user's intent, the search "
            "method actually used and its brief public rationale, then the actual outcome. "
            "Use only the supplied plan statuses/counts/evidence; do not invent inspected scenes "
            "or verified event order. Distinguish lowercase then within one shot from uppercase "
            "THEN separating keyframe events according to the user's requested result. "
            "Do not output internal reasoning, tool names, pool UUIDs or raw JSON."
        )
        self.context = {
            "user_request": request,
            "outcomes": [
                {
                    "plan": entry["plan"],
                    "status": entry["status"],
                    "count": len(entry.get("results", [])),
                    "error": entry.get("error"),
                    "rerank_status": entry.get("rerank_status"),
                    "step_trace": entry.get("step_trace", []),
                }
                for entry in entries
            ],
        }

    @staticmethod
    def specs():
        return []

    def execute(self, *args):
        raise ValueError("Search tools are unavailable during the final explanation")

    def prompt(self):
        return "Explain these actual search outcomes briefly:\n" + json.dumps(
            self.context, ensure_ascii=False
        )
