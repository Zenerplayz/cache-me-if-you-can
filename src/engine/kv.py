def kv_bytes_per_token(model_config, element_bytes: int = 2) -> int:
    """KV cache bytes for one token: 2 (K,V) * layers * kv_heads * head_dim * dtype bytes."""
    layers = int(model_config.num_hidden_layers)
    heads = getattr(model_config, "num_key_value_heads", None) or int(
        model_config.num_attention_heads
    )
    head_dim = getattr(model_config, "head_dim", None) or (
        int(model_config.hidden_size) // int(model_config.num_attention_heads)
    )
    return 2 * layers * int(heads) * int(head_dim) * int(element_bytes)


def mib(nbytes: int) -> float:
    return nbytes / 2**20
