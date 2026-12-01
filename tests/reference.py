"""Build independent Transformers logits for either a tiny hybrid or the pinned BF16 model."""

import argparse
import json
from pathlib import Path

from safetensors.torch import save_file
import torch
from transformers import Qwen3_5MoeForCausalLM, Qwen3_5MoeTextConfig


def tiny(model_dir):
    torch.manual_seed(188)
    config = Qwen3_5MoeTextConfig(
        vocab_size=256,
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        num_hidden_layers=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
        linear_conv_kernel_dim=4,
        linear_key_head_dim=32,
        linear_value_head_dim=32,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        shared_expert_intermediate_size=64,
        max_position_embeddings=128,
        eos_token_id=255,
        tie_word_embeddings=False,
        rope_parameters=dict(
            rope_type="default",
            rope_theta=10000.0,
            partial_rotary_factor=0.5,
            mrope_section=[3, 3, 2],
            mrope_interleaved=True,
        ),
    )
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    model = Qwen3_5MoeForCausalLM(config).eval().bfloat16()

    for layer in model.model.layers:
        if hasattr(layer, "linear_attn"):
            layer.linear_attn.A_log.data = layer.linear_attn.A_log.data.float()
            layer.linear_attn.norm.float()

    model_dir.mkdir(parents=True, exist_ok=True)
    cfg = config.to_dict()
    cfg.update(dtype="bfloat16", head_dim=32, eos_token_id=255)
    (model_dir / "config.json").write_text(
        json.dumps(dict(text_config=cfg, tie_word_embeddings=False))
    )
    (model_dir / "generation_config.json").write_text(json.dumps(dict(eos_token_id=[254, 255])))
    shards = [{}, {}]

    for i, (name, value) in enumerate(model.state_dict().items()):
        name = (
            name.replace("model.", "model.language_model.", 1)
            if name.startswith("model.")
            else name
        )
        shards[i % 2][name] = value.contiguous()

    index = {}

    for i, shard in enumerate(shards):
        filename = f"model-{i + 1:05}-of-00002.safetensors"
        save_file(shard, model_dir / filename)
        index.update(dict.fromkeys(shard, filename))

    (model_dir / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    cases = [
        dict(prompt_token_ids=[(13 * j + i * 23 + 4) % 253 for j in range(n)], steps=s)
        for i, (n, s) in enumerate([(3, 4), (9, 3), (35, 4), (1, 3)])
    ]
    return model.model, model.lm_head, cases


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["tiny", "full"])
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)

    if args.kind == "tiny":
        text, head, cases = tiny(args.model)
    else:
        from transformers import Qwen3_5MoeForConditionalGeneration

        model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
            args.model,
            dtype="auto",
            device_map={"": "cuda:0"},
            attn_implementation="eager",
            experts_implementation="eager",
            local_files_only=True,
        ).eval()
        text, head = model.model.language_model, model.lm_head
        cases = json.loads(Path(__file__).with_name("bf16_cases.json").read_text())["cases"]

    for i, case in enumerate(cases):
        prompt = case["prompt_token_ids"]
        ids = list(prompt)
        forced = case.get("reference_token_ids", [])
        reference = []

        for step in range(case.get("steps", len(forced))):
            inp = torch.tensor([ids], device=head.weight.device)
            hidden = text(input_ids=inp, use_cache=False).last_hidden_state
            logits = head(hidden[:, -1]).float().cpu()[0]

            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite reference logits")

            reference.append(logits)
            ids.append(forced[step] if forced else int(logits.argmax()))

        case["reference_token_ids"] = ids[len(prompt) :]
        torch.stack(reference).numpy().tofile(args.out / f"{i}.f32")

    (args.out / "cases.json").write_text(json.dumps({"cases": cases}, indent=2))


if __name__ == "__main__":
    main()
