"""Compare a GGUF's tensor names and shapes (and the metadata the engine reads) with the reference list of the GGUF the
engine was written for (research/_gguf-model-tensors.tsv, research/_gguf-model-dump.txt).
Runs in the vLLM image with ~/llama.cpp/gguf-py (see compare_gguf.sh):  python3 compare_gguf.py <file.gguf> <repo dir>
Prints the differences, the tensor types, and the chat template's sha256."""
import collections
import hashlib
import sys

sys.path.insert(0, "/llama.cpp/gguf-py")
import gguf  # noqa: E402

path, repo = sys.argv[1], sys.argv[2]
r = gguf.GGUFReader(path)

ref = {}
for line in open(repo + "/research/_gguf-model-tensors.tsv", encoding="utf-8"):
    name, typ, shape, _ = line.rstrip("\n").split("\t")
    ref[name] = (typ, shape)

got = {}
types = collections.Counter()
for t in r.tensors:
    shape = "[" + ", ".join(str(int(x)) for x in t.shape) + "]"
    got[t.name] = (t.tensor_type.name, shape)
    types[t.tensor_type.name] += 1

missing = sorted(set(ref) - set(got))
extra = sorted(set(got) - set(ref))
shape_diff = [(n, ref[n][1], got[n][1]) for n in sorted(set(ref) & set(got)) if ref[n][1] != got[n][1]]
print(f"tensors: {len(got)} (reference {len(ref)}); missing {len(missing)}, extra {len(extra)}, shape differences {len(shape_diff)}")
for n in missing[:20]:
    print("  missing:", n, ref[n])
for n in extra[:20]:
    print("  extra:  ", n, got[n])
for d in shape_diff[:20]:
    print("  shape:  ", d)
print("types:", dict(types))
by_role = collections.defaultdict(collections.Counter)
for n, (typ, _) in got.items():
    role = n.split(".", 2)[-1] if n.startswith("blk.") else n
    by_role[role][typ] += 1
for role in sorted(by_role):
    print(f"  {role:36s} {dict(by_role[role])}")

keys = ["general.architecture", "qwen35.block_count", "qwen35.context_length", "qwen35.embedding_length",
        "qwen35.feed_forward_length", "qwen35.attention.head_count", "qwen35.attention.head_count_kv",
        "qwen35.rope.dimension_sections", "qwen35.rope.freq_base", "qwen35.attention.layer_norm_rms_epsilon",
        "qwen35.attention.key_length", "qwen35.attention.value_length", "qwen35.ssm.conv_kernel",
        "qwen35.ssm.state_size", "qwen35.ssm.group_count", "qwen35.ssm.time_step_rank", "qwen35.ssm.inner_size",
        "qwen35.full_attention_interval", "qwen35.rope.dimension_count", "qwen35.nextn_predict_layers",
        "tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.padding_token_id",
        "tokenizer.ggml.bos_token_id", "tokenizer.ggml.add_bos_token"]
for k in keys:
    f = r.fields.get(k)
    if f is None:
        print(f"{k}: MISSING")
        continue
    v = f.contents()
    print(f"{k}: {v}")
tpl = r.fields["tokenizer.chat_template"].contents()
print("chat template sha256:", hashlib.sha256(tpl.encode("utf-8")).hexdigest(), "chars", len(tpl))
