from typing import Any

import requests


class APIError(RuntimeError):
    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(f"API error ({status_code}): {message}")
        self.status_code = status_code
        self.message = message


class JobMatchAPIClient:
    def __init__(self, base_url: str, timeout: int = 120) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        files: dict[str, Any] | None = None,
    ) -> Any:
        url = f"{self.base_url}{path}"
        try:
            resp = requests.request(
                method=method,
                url=url,
                params=params,
                json=json_body,
                files=files,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise APIError(
                0,
                f"Could not reach backend at {self.base_url}. Ensure FastAPI is running. ({exc})",
            ) from exc

        if resp.status_code >= 400:
            detail = resp.text
            try:
                payload = resp.json()
                if isinstance(payload, dict) and "detail" in payload:
                    detail = str(payload["detail"])
            except ValueError:
                pass
            raise APIError(resp.status_code, detail)

        return resp.json()

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def parse_resume(self, filename: str, file_bytes: bytes) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/candidates/parse-resume",
            files={"file": (filename, file_bytes, "application/pdf")},
        )

    def list_candidates(self, limit: int = 50) -> list[dict[str, Any]]:
        return self._request("GET", "/api/v1/candidates", params={"limit": limit})

    def create_candidate(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/api/v1/candidates", json_body=payload)

    def update_candidate(self, candidate_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("PUT", f"/api/v1/candidates/{candidate_id}", json_body=payload)

    def search_jobs(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/api/v1/search", json_body=payload)

    def compare_search(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/api/v1/search/compare", json_body=payload)

    def get_recommendations(
        self,
        candidate_id: str,
        *,
        mode: str = "weighted",
        top_k: int = 10,
        location: str | None = None,
        exclude_applied: bool = False,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "mode": mode,
            "top_k": top_k,
            "exclude_applied": exclude_applied,
        }
        if location and location.strip():
            params["location"] = location.strip()
        return self._request("GET", f"/api/v1/recommendations/{candidate_id}", params=params)

    def log_interaction(self, candidate_id: str, job_id: str, action: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/interactions",
            json_body={
                "candidate_id": candidate_id,
                "job_id": job_id,
                "action": action,
            },
        )

    def get_interactions(
        self,
        candidate_id: str,
        action: str | None = None,
        limit: int = 100,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit}
        if action:
            params["action"] = action
        return self._request("GET", f"/api/v1/interactions/{candidate_id}", params=params)

    def get_job(self, job_id: str) -> dict[str, Any]:
        return self._request("GET", f"/api/v1/jobs/{job_id}")

    def ingest_jobs_csv(self, filename: str, file_bytes: bytes) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/v1/jobs/ingest",
            files={"file": (filename, file_bytes, "text/csv")},
        )

    def expire_jobs(self) -> dict[str, Any]:
        return self._request("POST", "/api/v1/jobs/expire")
