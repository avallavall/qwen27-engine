"""Patch vLLM 0.32.0's Qwen3.5 model so each pipeline stage builds the input embedding only where it is used.

Upstream Qwen3_5Model.__init__ builds `embed_tokens` (vocab 248,320 x 5120, 2.37 GiB in BF16) on EVERY pipeline
stage, although only the first stage reads it (the V2 model runner computes inputs_embeds and runs the vision
encoder on the first PP rank only). llama.py and qwen2.py already guard it; this applies the same guard:
first rank, or last rank when the embeddings are tied, or when a drafter needs the target embedding.
Elsewhere the module is a PPMissingLayer, which AutoWeightsLoader skips. With PP=3 it frees 4.7 GiB.
"""
import pathlib
import py_compile

P = pathlib.Path("/usr/local/lib/python3.12/dist-packages/vllm/model_executor/models/qwen3_5.py")
s = P.read_text()

OLD = """        self.embed_tokens = VocabParallelEmbedding(
            self.vocab_size,
            config.hidden_size,
        )
"""
NEW = """        # q27 patch: build the input embedding only on the pipeline stage that uses it (as llama.py does).
        if (
            get_pp_group().is_first_rank
            or (getattr(config, "tie_word_embeddings", False) and get_pp_group().is_last_rank)
            or spec_decode_needs_target_embed(vllm_config)
        ):
            self.embed_tokens = VocabParallelEmbedding(
                self.vocab_size,
                config.hidden_size,
            )
        else:
            self.embed_tokens = PPMissingLayer()
"""
IMP_OLD = "    PPMissingLayer,\n    WeightsMapper,\n"
IMP_NEW = "    PPMissingLayer,\n    WeightsMapper,\n    spec_decode_needs_target_embed,\n"

assert s.count(OLD) == 1, "embed_tokens block not found exactly once"
assert s.count(IMP_OLD) == 1, "import block not found exactly once"
assert "get_pp_group" in s, "get_pp_group not imported"
s = s.replace(OLD, NEW).replace(IMP_OLD, IMP_NEW)
P.write_text(s)
py_compile.compile(str(P), doraise=True)
print("patched", P)
