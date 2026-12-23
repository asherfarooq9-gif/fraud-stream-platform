import json
import urllib.error
import urllib.request

import pytest

from fraudstream.health import serve


def test_health_endpoints_follow_the_checks_and_metrics_are_exposed() -> None:
    state = {"ready": False}
    server = serve(0, {"/healthz": lambda: True, "/readyz": lambda: state["ready"]})
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urllib.request.urlopen(f"{base}/healthz") as response:
            assert json.load(response) == {"ok": True}
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(f"{base}/readyz")
        assert error.value.code == 503
        with urllib.request.urlopen(f"{base}/metrics") as response:
            assert b"fraudstream_decisions_total" in response.read()
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(f"{base}/other")
        assert error.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
