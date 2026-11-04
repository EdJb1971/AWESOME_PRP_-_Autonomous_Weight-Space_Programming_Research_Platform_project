"""Independent post-cast metrics, budget, preview and operation acceptance."""

import asyncio
import hashlib

import pytest
import torch

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.config import get_settings
from weightforge.core.errors import Invalid
from weightforge.hardware.tensor_loader import get_tensor_loader
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest
from weightforge.transforms.manifest_validator import PatchManifest
from weightforge.transforms.rollback_manager import get_rollback_manager
from weightforge.transforms.transform_engine import get_weight_transform_engine


@pytest.fixture(params=["float32", "float16", "bfloat16"])
def handle(tmp_path, request):
    path = tmp_path / "edit-base"
    model = analytic_gpt2()
    with torch.no_grad():
        model.lm_head.weight.fill_(1)
    model.save_pretrained(path)
    save_tokenizer(path, 16)
    return get_model_runtime().load(LoadModelRequest(checkpoint_path=str(path), dtype=request.param))


def operation(handle, kind="sparse_edit", **changes):
    rows, cols = handle.module.lm_head.weight.shape
    body = {"model_id": handle.model_id, "target_layer": "lm_head.weight", "operation": kind}
    if kind == "sparse_edit":
        body.update(indices=[[0, 0]], values=[0.125])
    elif kind == "row_edit":
        body.update(axis_indices=[1], values=[0.125] * cols)
    elif kind == "column_edit":
        body.update(axis_indices=[2], values=[0.125] * rows)
    elif kind == "low_rank_update":
        body.update(rank=1, u_matrix=[[0.25]] * rows, v_matrix=[[0.5] * cols])
    else:
        body.update(scale_factor=1.125)
    body.update(changes)
    return PatchManifest(**body)


def apply(manifest):
    return asyncio.run(get_weight_transform_engine().apply_patch(manifest))


def files():
    return {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in get_settings().data_dir.rglob("*") if p.is_file()
    }


@pytest.mark.parametrize("kind", ["sparse_edit", "row_edit", "column_edit", "scalar_scale", "low_rank_update"])
def test_every_operation_preview_matches_commit_and_is_bit_reversible_r1(handle, kind):
    original = handle.state_id, handle.verify_state(), dict(handle.state_records)
    before = handle.module.lm_head.weight.detach().clone()
    before_files = files()
    preview = apply(operation(handle, kind, dry_run=True))
    assert preview.dry_run and not preview.committed and preview.patch_id is None
    assert preview.budget_cleared and preview.budget_violations == []
    assert (handle.state_id, handle.verify_state(), handle.state_records) == original
    assert files() == before_files
    committed = apply(operation(handle, kind))
    after = handle.module.lm_head.weight.detach()
    delta = after.double() - before.double()
    assert committed.committed and not committed.dry_run
    assert committed.delta_norm == float(delta.norm()) == preview.delta_norm
    assert committed.delta_linf == float(delta.abs().max())
    assert committed.changed_elements == int(torch.count_nonzero(delta))
    assert committed.relative_norm == float(delta.norm() / before.double().norm())
    assert committed.patched_hash == preview.patched_hash
    assert handle.verify_state() == preview.candidate_content_digest
    if kind == "row_edit":
        assert torch.equal(after[0], before[0]) and torch.equal(after[1], before[1] + 0.125)
    elif kind == "column_edit":
        assert torch.equal(after[:, 0], before[:, 0]) and torch.equal(after[:, 2], before[:, 2] + 0.125)
    record = get_rollback_manager().stack(handle.model_id).patches[0]
    assert record.operation == kind
    get_rollback_manager().revert(handle.model_id, committed.patch_id)
    assert (handle.state_id, handle.verify_state()) == original[:2]
    assert torch.equal(handle.module.lm_head.weight, before)


@pytest.mark.parametrize("kind", ["sparse_edit", "row_edit", "column_edit", "scalar_scale", "low_rank_update"])
@pytest.mark.parametrize("budget", ["max_delta_l2", "max_delta_linf", "max_touched_elements", "max_relative_norm"])
def test_every_operation_enforces_every_realised_budget_atomically(handle, kind, budget):
    before = handle.state_id, handle.verify_state(), files()
    manifest = operation(handle, kind, **{budget: 0})
    preview = apply(manifest.model_copy(update={"dry_run": True}))
    assert preview.budget_violations == [budget]
    assert not preview.budget_cleared
    with pytest.raises(Invalid, match=budget):
        apply(manifest)
    assert (handle.state_id, handle.verify_state(), files()) == before


def test_rounding_error_and_budget_use_actual_cast_values(handle):
    dtype = next(handle.module.parameters()).dtype
    value = {torch.float32: 0.0006, torch.float16: 0.0006, torch.bfloat16: 0.005}[dtype]
    manifest = operation(handle, values=[value], dry_run=True)
    result = apply(manifest)
    intended = torch.tensor(1, dtype=torch.float32) + torch.tensor(value, dtype=torch.float32)
    realised = intended.to(dtype).double() - 1
    rounding = intended.to(dtype).double() - intended.double()
    assert result.delta_norm == abs(float(realised))
    assert result.rounding_l2 == result.rounding_linf == abs(float(rounding))
    assert result.intended_delta_norm == abs(float(intended.double() - 1))
    if dtype != torch.float32:
        assert result.delta_norm > result.intended_delta_norm
        limit = (result.delta_norm + result.intended_delta_norm) / 2
        with pytest.raises(Invalid, match="max_delta_l2"):
            apply(manifest.model_copy(update={"dry_run": False, "max_delta_l2": limit}))


def test_rounded_away_delta_has_zero_realised_budget_cost(handle):
    if next(handle.module.parameters()).dtype == torch.float32:
        delta = 1e-9
    else:
        delta = 1e-5
    result = apply(operation(handle, values=[delta], max_delta_l2=0, max_delta_linf=0))
    assert result.delta_norm == 0 and result.changed_elements == 0 and result.touched_elements == 1


@pytest.mark.parametrize("shape,coordinate", [((3,), [2]), ((2, 3, 4), [1, 2, 3]), ((), [])])
def test_sparse_coordinates_are_nd_including_scalar(shape, coordinate):
    loader = get_tensor_loader()
    loader.register_in_memory_model("nd", {"p": torch.ones(shape)})
    result = apply(
        PatchManifest(model_id="nd", target_layer="p", operation="sparse_edit", indices=[coordinate], values=[2])
    )
    value = loader.load_tensor_slice("nd", "p")
    assert value[tuple(coordinate)].item() == 3
    get_rollback_manager().revert("nd", result.patch_id)
    assert torch.equal(loader.load_tensor_slice("nd", "p"), torch.ones(shape))


def test_zero_parameter_relative_norm_is_explicit():
    loader = get_tensor_loader()
    loader.register_in_memory_model("zero", {"p": torch.zeros(4)})
    manifest = PatchManifest(
        model_id="zero",
        target_layer="p",
        operation="sparse_edit",
        indices=[[0]],
        values=[1],
        dry_run=True,
        max_relative_norm=100,
    )
    report = apply(manifest)
    assert report.relative_norm is None and report.budget_violations == ["max_relative_norm"]
    with pytest.raises(Invalid, match="max_relative_norm"):
        apply(manifest.model_copy(update={"dry_run": False}))


def test_category_is_server_derived_and_not_a_request_schema_field(handle):
    body = operation(handle, "scalar_scale", dry_run=True).model_dump()
    body["transform_type"] = "DIRECT_WSP"
    assert apply(PatchManifest(**body)).category == "CONVENTIONAL"
    assert "transform_type" not in PatchManifest.model_json_schema()["properties"]


def test_duplicate_sparse_coordinates_count_once_and_use_last_value(handle):
    report = apply(operation(handle, indices=[[0, 0], [0, 0]], values=[10, 0.125], max_touched_elements=1))
    assert report.touched_elements == report.changed_elements == 1
    assert handle.module.lm_head.weight[0, 0] == 1.125


def test_noncontiguous_parameter_storage_edits_and_reverts():
    loader = get_tensor_loader()
    initial = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    loader.register_in_memory_model("strided", {"p": initial})
    parameter = loader.parameter("strided", "p")
    with torch.no_grad():
        parameter.data = parameter.data.t().contiguous().t()
    assert not parameter.is_contiguous()
    result = apply(
        PatchManifest(model_id="strided", target_layer="p", operation="sparse_edit", indices=[[1, 2]], values=[2])
    )
    assert parameter[1, 2] == 7
    get_rollback_manager().revert("strided", result.patch_id)
    assert torch.equal(parameter, initial)


@pytest.mark.parametrize(
    "body",
    [
        {"operation": "sparse_edit", "indices": [[0.5, 0]], "values": [1]},
        {"operation": "sparse_edit", "indices": [[-1, 0]], "values": [1]},
        {"operation": "row_edit", "axis_indices": [0, 0], "values": [1]},
        {"operation": "sparse_edit", "indices": [[0, 0]], "values": [1], "max_touched_elements": 0.5},
    ],
)
def test_malformed_coordinates_and_budgets_are_schema_errors(body):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        PatchManifest(model_id="m", target_layer="p", **body)


def test_row_broadcast_and_invalid_vector_size(handle):
    before = handle.module.lm_head.weight.detach().clone()
    result = apply(operation(handle, "row_edit", values=[0.125]))
    assert result.touched_elements == before.shape[1]
    assert torch.equal(handle.module.lm_head.weight[1], before[1] + 0.125)
    with pytest.raises(Invalid, match="flat delta values"):
        apply(operation(handle, "column_edit", values=[1, 2]))
