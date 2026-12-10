"""Check native row IDs at sentence boundaries using oMLX's SSD-offload hash."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace, MethodType
import numpy as np
import mlx.core as mx
from omlx.utils.model_loading import maybe_apply_pre_load_patches

root = Path(sys.argv[1]).resolve()
maybe_apply_pre_load_patches(str(root),SimpleNamespace(qwen4_ple_ssd_offload=True,mtp_enabled=False),for_vlm=True)
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpNGramEmbedding
weights = mx.load(str(root/"block.safetensors"))
prefix = "language_model.model.layers.1.ple.ple_embedding."
host = SimpleNamespace(eos_token_id=248044,ngram_size=3,heads_per_ngram=8)
host._host_hash = tuple(np.array(weights[prefix+k]) for k in ("layer_multipliers","ngram_heads_vocab_sizes","ngram_heads_offsets"))
host._host_shift_right_ignore_eos = MethodType(Qwen4ExpNGramEmbedding._host_shift_right_ignore_eos,host)
tokens = [0,1,248044,248044,79,100002,248045,834,248319]
expected = Qwen4ExpNGramEmbedding._host_ngram_indices(host,np.array([tokens],dtype=np.int64),len(tokens))
actual = json.loads(subprocess.check_output([Path(".build/release/qwen-agent").resolve(),"ngram",root,json.dumps(tokens)]))
np.testing.assert_array_equal(actual,expected[0])
print(f"{len(tokens)*16} n-gram row IDs match, including consecutive EOS and the largest token ID")

