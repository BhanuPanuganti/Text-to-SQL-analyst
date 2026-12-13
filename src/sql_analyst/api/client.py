"""Typed HTTP client for the API, used by the Streamlit app."""

from __future__ import annotations

import httpx

from sql_analyst.api.schemas import AskResponse, HealthResponse

TIMEOUT_S = 180.0  # rate-limit waits and repairs can make one question slow


class ApiError(Exception):
    """The API refused the request or couldn't be reached; the text is fit to show users."""

    def __init__(self, message: str, *, expired: bool = False) -> None:
        super().__init__(message)
        self.expired = expired  # the conversation is gone: start a new one


class ApiClient:
    def __init__(self, base_url: str, http: httpx.Client | None = None) -> None:
        self._http = http or httpx.Client(base_url=base_url, timeout=TIMEOUT_S)

    def _request(self, method: str, path: str, body: dict | None = None) -> dict:
        try:
            resp = self._http.request(method, path, json=body)
        except httpx.TimeoutException as exc:
            raise ApiError("The analyst took too long to answer. Please try again.") from exc
        except httpx.HTTPError as exc:
            raise ApiError("Can't reach the analyst service. Is the API running?") from exc
        if resp.status_code == 422:
            raise ApiError("That question is empty or too long.")
        if resp.is_error:
            detail = None
            if resp.headers.get("content-type", "").startswith("application/json"):
                detail = resp.json().get("detail")
            raise ApiError(
                detail or "Something went wrong on the server. Please try again.",
                expired=resp.status_code == 404 and detail is not None,
            )
        return resp.json()

    def ask(self, question: str, thread_id: str | None = None) -> AskResponse:
        body = {"question": question, "thread_id": thread_id}
        return AskResponse.model_validate(self._request("POST", "/ask", body))

    def clarify(self, thread_id: str, answer: str) -> AskResponse:
        body = {"thread_id": thread_id, "answer": answer}
        return AskResponse.model_validate(self._request("POST", "/clarify", body))

    def health(self) -> HealthResponse:
        return HealthResponse.model_validate(self._request("GET", "/health"))
