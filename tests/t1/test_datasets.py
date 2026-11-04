"""Registry, privacy, corruption and adversarial JSONL ingestion contracts."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from weightforge.config import get_settings
from weightforge.core.singletons import reset_singletons
from weightforge.datasets.registry import canonical, dataset_root, get_dataset_registry
from weightforge.main import app

TOKEN = "test-only-token-00000000000000000000000000000000"
AUTH = {"Authorization": "Bearer " + TOKEN, "Content-Type": "application/x-ndjson"}


@pytest.fixture
def client():
    return TestClient(app, headers=AUTH)


def encode(*records):
    return ("\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n").encode()


def upload(client, data=None, name="Research fixture"):
    return client.post(
        "/api/v1/datasets/import",
        params={"name": name},
        content=data if data is not None else encode({"prompt": "Question", "target": "secret"}),
    )


def published():
    return [p for p in dataset_root().glob("*") if not p.name.startswith(".")]


def test_import_hash_semantic_dedup_metadata_and_restart(client):
    record = {
        "prompt": "Q",
        "target": "A",
        "metadata": {"nested": [1, {"a": True}]},
        "group_id": "paraphrases",
        "relation": "inverse",
        "example_id": "source-identity",
    }
    response = upload(client, encode(record))
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["deduplicated"] is False
    info = result["dataset"]
    reset_singletons()
    actual_info, records = get_dataset_registry().read_verified(info["dataset_id"])
    assert records[0].metadata == record["metadata"]
    assert records[0].group_id == "paraphrases"
    assert records[0].relation == "inverse"
    assert records[0].example_id == "source-identity"
    assert info["content_hash"] == hashlib.sha256(canonical(records[0])).hexdigest()
    assert actual_info.model_dump() == info
    # Whitespace/key order do not create a different semantic dataset.
    second = upload(client, json.dumps(record, sort_keys=True, indent=None).encode(), name="another name")
    assert second.status_code == 200
    assert second.json() == {"dataset": info, "deduplicated": True}
    for change in ({"metadata": {"other": 1}}, {"split": "test"}, {"target": "B"}, {"group_id": "new"}):
        assert upload(client, encode(record | change)).json()["dataset"]["dataset_id"] != info["dataset_id"]


@pytest.mark.parametrize("split", ["dev", "val", "test"])
def test_no_public_labels_choices_metadata_or_imported_ids(client, split):
    secret = "DO_NOT_EXPOSE_TARGET"
    record = {
        "task": "choice",
        "split": split,
        "prompt": "Select a colour",
        "choices": [secret, "blue"],
        "label": 0,
        "metadata": {"target": secret},
        "group_id": secret,
        "example_id": secret,
    }
    result = upload(client, encode(record))
    assert result.status_code == 200
    dataset_id = result.json()["dataset"]["dataset_id"]
    for url in (
        "/api/v1/datasets",
        f"/api/v1/datasets/{dataset_id}",
        f"/api/v1/datasets/{dataset_id}/examples?split={split}",
    ):
        response = client.get(url)
        assert response.status_code == 200
        assert secret not in response.text
    examples = client.get(f"/api/v1/datasets/{dataset_id}/examples?split={split}").json()
    assert examples["items"] == [{"example_id": "record-00000001", "prompt": record["prompt"]}]
    schemas = app.openapi()["components"]["schemas"]
    assert set(schemas["PublicExample"]["properties"]) == {"example_id", "prompt"}
    assert "DatasetRecord" not in schemas


@pytest.mark.parametrize(
    "raw",
    [
        b'{"prompt":"Q","target":"A","prompt":"duplicate"}',
        b'{"prompt":"Q","target":"A","metadata":{"x":1,"x":2}}',
        b'{"prompt":"Q","target":"A","metadata":{"x":NaN}}',
        b'{"prompt":"Q","target":"A","metadata":{"x":1e999}}',
        b'{"prompt":"Q","target":"\xff"}',
        b'\xef\xbb\xbf{"prompt":"Q","target":"A"}',
        b"not JSON",
        b"[]",
        b"null",
        b"\n",
        b'{"prompt":"Q","target":"\\ud800"}',
        encode({"prompt": "Q"}),
        encode({"prompt": "Q", "target": 12}),
        encode({"prompt": "Q", "target": "A", "split": "training"}),
        encode({"prompt": "Q", "target": "A", "unknown": 1}),
        encode({"prompt": "Q", "task": "choice", "choices": ["a", "b"], "label": True}),
        encode({"prompt": "Q", "task": "choice", "choices": ["a", "b"], "label": 2}),
        encode({"prompt": "Q", "task": "choice", "choices": ["a", "a"], "label": 0}),
        encode({"prompt": "Q", "task": "lm", "target": "A"}),
        encode({"prompt": "Q", "target": "A", "metadata": {"large": "x" * 4096}}),
        b'{"prompt":"Q","target":"A","metadata":{"deep":' + b"[" * 14 + b"0" + b"]" * 14 + b"}}",
    ],
)
def test_reject_whole_import_on_invalid_second_record(client, raw):
    response = upload(client, encode({"prompt": "Valid", "target": "secret"}) + raw)
    assert response.status_code == 400, response.text
    assert "Line 2" in response.json()["detail"]
    assert "secret" not in response.text
    assert not published()
    assert not list(dataset_root().glob(".stage-*"))
    assert not list(dataset_root().glob(".upload-*"))


@pytest.mark.parametrize(
    "setting,value,data,line",
    [
        ("max_dataset_records", 1, encode({"prompt": "a", "target": "b"}, {"prompt": "c", "target": "d"}), 2),
        ("max_dataset_line_bytes", 300, encode({"prompt": "Q", "target": "x" * 400}), 1),
        ("max_dataset_upload_bytes", 100, encode({"prompt": "Q", "target": "x" * 200}), None),
    ],
)
def test_limits(client, monkeypatch, setting, value, data, line):
    monkeypatch.setattr(get_settings(), setting, value)
    response = upload(client, data)
    assert response.status_code == 413
    if line:
        assert f"Line {line}" in response.json()["detail"]
    assert not published()


def test_empty_duplicate_ids_invalid_type_and_auth(client):
    assert upload(client, b"").status_code == 400
    record = {"prompt": "Q", "target": "A", "example_id": "same"}
    response = upload(client, encode(record, record))
    assert response.status_code == 400
    assert "Line 2" in response.json()["detail"]
    assert (
        client.post("/api/v1/datasets/import?name=N", content=b"x", headers={"Content-Type": "text/plain"}).status_code
        == 400
    )
    assert TestClient(app).post("/api/v1/datasets/import?name=N", content=b"x").status_code == 401
    assert TestClient(app).get("/api/v1/datasets").status_code == 401
    assert client.get("/api/v1/datasets/" + "0" * 64).status_code == 404
    assert client.get("/api/v1/datasets/not-a-hash").status_code == 400
    assert not published()


def test_starters_pagination_and_task_forms(client):
    catalog = client.get("/api/v1/datasets/starters")
    assert catalog.status_code == 200
    assert len(catalog.json()) == 4
    for starter in catalog.json():
        result = client.post("/api/v1/datasets/starters/" + starter["key"])
        assert result.status_code == 200, result.text
        info = result.json()["dataset"]
        assert info["splits"] == {"dev": 3, "val": 3, "test": 3}
        assert info["records"] == 9
        url = f"/api/v1/datasets/{info['dataset_id']}/examples?split=test&offset=1&limit=1"
        page = client.get(url).json()
        assert len(page["items"]) == 1 and page["total"] == 3
        assert client.post("/api/v1/datasets/starters/" + starter["key"]).json()["deduplicated"] is True
    listing = client.get("/api/v1/datasets?offset=1&limit=2").json()
    assert listing["total"] == 4 and len(listing["items"]) == 2
    assert client.get("/api/v1/datasets?limit=101").status_code == 422
    assert client.post("/api/v1/datasets/starters/unknown").status_code == 404


def test_choice_without_task_and_literal_version_validation(client):
    result = upload(client, encode({"prompt": "Q", "choices": ["a", "b"], "label": 1}))
    assert result.status_code == 200
    assert result.json()["dataset"]["tasks"]["choice"] == 1
    assert upload(client, encode({"schema_version": True, "prompt": "Q", "target": "A"})).status_code == 400


def test_public_dataset_response_schema_graph_contains_no_private_fields():
    spec = app.openapi()
    components = spec["components"]["schemas"]
    visited = set()

    def visit(node):
        if isinstance(node, list):
            for child in node:
                visit(child)
        elif isinstance(node, dict):
            assert not (
                {"target", "choices", "label", "metadata", "group_id", "relation"} & set(node.get("properties", {}))
            )
            if "$ref" in node:
                name = node["$ref"].rsplit("/", 1)[-1]
                if name not in visited:
                    visited.add(name)
                    visit(components[name])
            for child in node.values():
                visit(child)

    for path, operations in spec["paths"].items():
        if path.startswith("/api/v1/datasets"):
            for operation in operations.values():
                visit(operation.get("responses", {}))
    assert "PublicExample" in visited


def test_publish_failure_removes_staging_and_does_not_register(client, monkeypatch):
    from pathlib import Path

    original = Path.rename

    def failing_rename(self, target):
        if self.name.startswith(".stage-"):
            raise OSError("injected publication failure")
        return original(self, target)

    monkeypatch.setattr(Path, "rename", failing_rename)
    assert upload(client).status_code == 409
    assert not published()
    assert not list(dataset_root().glob(".stage-*"))
    assert not list(dataset_root().glob(".upload-*"))


@pytest.mark.parametrize("filename", ["records.jsonl", "manifest.json"])
def test_missing_registered_files_are_integrity_failures(client, filename):
    info = upload(client).json()["dataset"]
    (dataset_root() / info["dataset_id"] / filename).unlink()
    assert client.get(f"/api/v1/datasets/{info['dataset_id']}/examples").status_code == 409


@pytest.mark.parametrize("file", ["records.jsonl", "manifest.json"])
def test_tamper_rejected_before_read_or_dedup(client, file):
    result = upload(client).json()["dataset"]
    path = dataset_root() / result["dataset_id"] / file
    if file == "records.jsonl":
        path.write_bytes(encode({"prompt": "changed", "target": "A"}))
    else:
        path.write_text('{"dataset_id":"wrong"}')
    assert client.get(f"/api/v1/datasets/{result['dataset_id']}/examples").status_code == 409
    assert upload(client).status_code == 409


def test_parallel_import_dedup_and_capacity(client, monkeypatch, tmp_path):
    source = tmp_path / "records.jsonl"
    source.write_bytes(encode({"prompt": "Q", "target": "A"}))
    registry = get_dataset_registry()
    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(lambda _: registry.import_file(source, "N"), range(32)))
    assert sum(not outcome.deduplicated for outcome in outcomes) == 1
    assert len(published()) == 1
    monkeypatch.setattr(get_settings(), "max_registered_datasets", 1)
    assert upload(client).status_code == 409


async def ingress(chunks, headers=(), authenticated=True, disconnect=False):
    events = [
        {"type": "http.request", "body": chunk, "more_body": index < len(chunks) - 1 or disconnect}
        for index, chunk in enumerate(chunks)
    ]
    if disconnect:
        events.append({"type": "http.disconnect"})
    sent = []

    async def receive():
        return events.pop(0) if events else {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "scheme": "http",
        "method": "POST",
        "path": "/api/v1/datasets/import",
        "raw_path": b"/api/v1/datasets/import",
        "root_path": "",
        "query_string": b"name=stream",
        "server": ("testserver", 80),
        "client": ("127.0.0.1", 1000),
        "headers": [(b"content-type", b"application/x-ndjson"), *headers]
        + ([(b"authorization", ("Bearer " + TOKEN).encode())] if authenticated else []),
    }
    await app(scope, receive, send)
    return sent[0]["status"], b"".join(message.get("body", b"") for message in sent[1:])


@pytest.mark.parametrize(
    "mode,status", [("chunked", 200), ("trailing", 413), ("dishonest", 400), ("disconnect", 400), ("unauthorized", 401)]
)
async def test_streaming_atomicity(mode, status, monkeypatch):
    data = encode({"prompt": "Q", "target": "A"})
    # Leave canonical expansion room; trailing overflow still occurs before publication.
    cap = 512
    monkeypatch.setattr(get_settings(), "max_dataset_upload_bytes", cap)
    chunks = [data[:9], data[9:]]
    headers = []
    if mode == "trailing":
        chunks.append(b" " * cap)
    if mode == "dishonest":
        headers = [(b"content-length", str(len(data) - 1).encode())]
    actual, body = await ingress(chunks, headers, authenticated=mode != "unauthorized", disconnect=mode == "disconnect")
    assert actual == status, body
    assert len(published()) == (1 if status == 200 else 0)
    assert not list(dataset_root().glob(".upload-*"))
    if mode == "trailing":
        assert b"Line 2" in body


def test_symlink_root_escape_refused(client, tmp_path):
    root = dataset_root()
    root.parent.mkdir(parents=True, exist_ok=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        root.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Windows symlinks require Developer Mode or admin")
    assert upload(client).status_code == 400
    assert list(outside.iterdir()) == []
