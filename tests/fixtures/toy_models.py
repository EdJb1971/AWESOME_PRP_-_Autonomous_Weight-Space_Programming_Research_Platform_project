"""Analytic GPT-2 fixtures: identity blocks, a planted feature and a uniform copy head.

No training or pretrained downloads. Token 4 embeds e0-e1; token 5 embeds its negative.
LayerNorm output has a closed form, so tests can check independently computed logits.
"""

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast


def save_tokenizer(path, vocab_size=128):
    vocabulary = {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3, "clean": 4, "corrupt": 5, "target": 6}
    vocabulary.update({f"word{i}": i for i in range(7, vocab_size)})
    backend = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", bos_token="[BOS]", eos_token="[EOS]", unk_token="[UNK]"
    )
    tokenizer.save_pretrained(path)


def analytic_gpt2(kind="identity"):
    config = GPT2Config(
        n_layer=2,
        n_head=2,
        n_embd=8,
        n_positions=32,
        vocab_size=16,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        tie_word_embeddings=False,
        resid_pdrop=0,
        embd_pdrop=0,
        attn_pdrop=0,
    )
    config._attn_implementation = "eager"
    if kind == "localized":
        config.activation_function = "relu"
    model = GPT2LMHeadModel(config).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        for module in model.modules():
            if isinstance(module, torch.nn.LayerNorm):
                module.weight.fill_(1)
        direction = torch.tensor([1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        model.transformer.wte.weight[4].copy_(direction)
        model.transformer.wte.weight[5].copy_(-direction)
        model.lm_head.weight[6].copy_(direction)
        if kind == "planted":
            # Block 1 writes a constant feature +2v through the MLP output bias.
            model.transformer.h[1].mlp.c_proj.bias.copy_(2 * direction)
        elif kind == "copy":
            # Equal Q/K (zero) gives uniform causal attention. Values copy the first head.
            attention = model.transformer.h[0].attn
            attention.c_attn.weight[:4, 16:20].copy_(torch.eye(4))
            attention.c_proj.weight[:4, :4].copy_(torch.eye(4))
        elif kind == "localized":
            # Only a clean token writes feature v, and only through block 1's MLP.
            feature = torch.tensor([0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0])
            model.lm_head.weight[6].copy_(feature)
            model.transformer.h[1].mlp.c_fc.weight[0, 0] = 1
            model.transformer.h[1].mlp.c_proj.weight[0].copy_(feature)
        elif kind != "identity":
            raise ValueError(kind)
    return model
