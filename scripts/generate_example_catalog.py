"""Generate 3 verified .wfpatch example catalog artifacts for demo and replay showcase (Slice 10.4)."""

import json
from pathlib import Path

import torch

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer
from weightforge.catalog.catalog_models import CatalogRegistrationRequest
from weightforge.catalog.catalog_service import get_catalog_service
from weightforge.config import get_settings
from weightforge.datasets.registry import get_dataset_registry
from weightforge.evaluation.regression_matrix import get_regression_service
from weightforge.evaluation.regression_schemas import CandidateRegressionRequest
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest
from weightforge.transforms.manifest_validator import PatchManifest, TransformOperation
from weightforge.transforms.rollback_manager import get_rollback_manager
from weightforge.transforms.transform_engine import get_weight_transform_engine


async def generate_verified_wfpatch_examples(output_dir: Path, *, tmp_dir: Path) -> list[Path]:
    torch.use_deterministic_algorithms(True)
    settings = get_settings()
    models_dir = settings.models_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    base_dir = models_dir / "example-catalog-gpt2"
    analytic_gpt2("identity").save_pretrained(base_dir)
    save_tokenizer(base_dir, 16)

    handle = get_model_runtime().load(LoadModelRequest(checkpoint_path="example-catalog-gpt2"))
    reg_ds = get_dataset_registry()

    def _make_ds(fname: str, title: str, records: list[dict]) -> str:
        p = tmp_dir / fname
        p.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
        return reg_ds.import_file(p, title).dataset.dataset_id

    target_ds = _make_ds(
        "ex_target.jsonl",
        "Example Target Panel",
        [
            {
                "split": "val",
                "prompt": " ".join([f"word{7 + i}"] * i + ["clean"]),
                "target": "target",
                "contrast": "word7",
                "group_id": f"tg-{i}",
            }
            for i in range(6)
        ],
    )
    lm_ds = _make_ds(
        "ex_lm.jsonl",
        "Example LM",
        [
            {
                "split": "val",
                "task": "lm",
                "prompt": " ".join([f"word{7 + i}"] * (i + 1) + ["clean", f"word{7 + i}"]),
                "group_id": f"lmg-{i}",
            }
            for i in range(6)
        ],
    )
    nb_ds = _make_ds(
        "ex_nb.jsonl",
        "Example Neighbourhood",
        [
            {
                "split": "val",
                "prompt": " ".join([f"word{7 + i}"] * (i + 1) + ["clean"]),
                "target": "target",
                "contrast": "word7",
                "group_id": f"ng-{i}",
                "relation": "neighbourhood",
            }
            for i in range(6)
        ],
    )
    u1_ds = _make_ds(
        "ex_u1.jsonl",
        "Example Unrelated 1",
        [
            {
                "split": "val",
                "prompt": " ".join([f"word{8 + (i % 5)}"] * (i + 1) + ["clean"]),
                "target": "word8",
                "contrast": "word9",
                "group_id": f"ua-{i}",
            }
            for i in range(6)
        ],
    )
    u2_ds = _make_ds(
        "ex_u2.jsonl",
        "Example Unrelated 2",
        [
            {
                "split": "val",
                "prompt": " ".join([f"word{9 + (i % 4)}"] * (i + 1) + ["clean"]),
                "target": "word10",
                "contrast": "word11",
                "group_id": f"ub-{i}",
            }
            for i in range(6)
        ],
    )

    specs = [
        (
            "example-1-sparse-unembed",
            [[6, i] for i in range(8)],
            [1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "Promote target via 8-coordinate unembedding edit (scale 1.0)",
        ),
        (
            "example-2-sparse-gentle",
            [[6, i] for i in range(8)],
            [0.8, -0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "Promote target via 8-coordinate unembedding edit (scale 0.8)",
        ),
        (
            "example-3-sparse-mild",
            [[6, i] for i in range(8)],
            [0.9, -0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            "Promote target via 8-coordinate unembedding edit (scale 0.9)",
        ),
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    written_paths: list[Path] = []

    for slug, indices, values, hypothesis in specs:
        patch_res = await get_weight_transform_engine().apply_patch(
            PatchManifest(
                model_id=handle.model_id,
                patch_name=slug,
                target_layer="lm_head.weight",
                operation=TransformOperation.SPARSE_EDIT,
                indices=indices,
                values=values,
                max_delta_l2=20.0,
            )
        )
        assert patch_res.patch_id is not None

        reg_req = CandidateRegressionRequest(
            comparison={
                "model_id": handle.model_id,
                "patch_id": patch_res.patch_id,
                "resamples": 999,
                "protocol": {
                    "objective": hypothesis,
                    "decision_rule": "requirements",
                    "max_new_tokens": 1,
                    "panels": [
                        {
                            "dataset_id": target_ds,
                            "split": "val",
                            "requirements": [{"metric": "logit_difference", "direction": "maximize"}],
                        }
                    ],
                },
            },
            suite={
                "checks": [
                    {
                        "name": "General LM",
                        "category": "general_lm",
                        "dataset_id": lm_ds,
                        "split": "val",
                        "metric": "perplexity",
                        "max_absolute_loss": 50.0,
                    },
                    {
                        "name": "Neighbourhood",
                        "category": "neighbourhood",
                        "dataset_id": nb_ds,
                        "split": "val",
                        "metric": "logit_difference",
                        "max_absolute_loss": 5.0,
                    },
                    {
                        "name": "Unrelated A",
                        "category": "unrelated",
                        "dataset_id": u1_ds,
                        "split": "val",
                        "metric": "logit_difference",
                        "max_absolute_loss": 5.0,
                    },
                    {
                        "name": "Unrelated B",
                        "category": "unrelated",
                        "dataset_id": u2_ds,
                        "split": "val",
                        "metric": "logit_difference",
                        "max_absolute_loss": 5.0,
                    },
                ]
            },
        )
        reg_report = get_regression_service().run(reg_req)
        cat_record = await get_catalog_service().register_patch(
            CatalogRegistrationRequest(regression_id=reg_report.regression_id, hypothesis=hypothesis)
        )
        wfpatch_bytes = await get_catalog_service().export_wfpatch_bytes(cat_record.catalog_id)
        out_file = output_dir / f"{slug}.wfpatch"
        out_file.write_bytes(wfpatch_bytes)
        written_paths.append(out_file)

        get_rollback_manager().revert(handle.model_id, patch_res.patch_id)

    return written_paths
