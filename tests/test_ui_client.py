from unittest.mock import MagicMock, patch

import pytest

from ui.api_client import APIError, JobMatchAPIClient


def test_api_client_success_and_error_handling() -> None:
    client = JobMatchAPIClient("http://localhost:8000/")

    mock_ok = MagicMock()
    mock_ok.status_code = 200
    mock_ok.json.return_value = {"status": "ok"}

    with patch("ui.api_client.requests.request", return_value=mock_ok) as req_mock:
        res = client.health()
        assert res == {"status": "ok"}
        req_mock.assert_called_once_with(
            method="GET",
            url="http://localhost:8000/health",
            params=None,
            json=None,
            files=None,
            timeout=120,
        )

    mock_err = MagicMock()
    mock_err.status_code = 503
    mock_err.text = '{"detail":"LTR model missing"}'
    mock_err.json.return_value = {"detail": "LTR model missing"}

    with patch("ui.api_client.requests.request", return_value=mock_err):
        with pytest.raises(APIError) as exc_info:
            client.get_recommendations("cand-1", mode="ltr")
        assert exc_info.value.status_code == 503
        assert "LTR model missing" in exc_info.value.message
