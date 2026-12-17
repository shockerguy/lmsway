"""ctypes bindings for the parts of libllama (llama.cpp release b13171) that LMSway uses.

The struct layouts and signatures below follow include/llama.h, ggml/include/ggml.h and
ggml/include/ggml-backend.h at tag b13171, which is the build ./init.sh installs. A different
build may change them: check_layout() catches the most likely breakage (the default params
coming back as garbage) when the library is loaded.
"""
import ctypes
import glob
import os
import sys
from ctypes import (
    CFUNCTYPE, POINTER, Structure, c_bool, c_char, c_char_p, c_float, c_int, c_int8, c_int32,
    c_int64, c_size_t, c_uint8, c_uint32, c_void_p,
)

llama_token = c_int32
llama_pos = c_int32
llama_seq_id = c_int32

# bool (*ggml_backend_sched_eval_callback)(struct ggml_tensor * t, bool ask, void * user_data)
EVAL_CALLBACK = CFUNCTYPE(c_bool, c_void_p, c_bool, c_void_p)
# void (*ggml_log_callback)(enum ggml_log_level level, const char * text, void * user_data)
LOG_CALLBACK = CFUNCTYPE(None, c_int, c_char_p, c_void_p)

LLAMA_PROCESS_TYPE_DECODE = 1
LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY = 1
LLAMA_DEFAULT_SEED = 0xFFFFFFFF
GGML_TYPE_F32 = 0
GGML_MAX_DIMS = 4


class llama_model_params(Structure):
    _fields_ = [
        ("devices", c_void_p),
        ("tensor_buft_overrides", c_void_p),
        ("n_gpu_layers", c_int32),
        ("split_mode", c_int),
        ("load_mode", c_int),
        ("lazy_mode", c_int),
        ("main_gpu", c_int32),
        ("tensor_split", POINTER(c_float)),
        ("progress_callback", c_void_p),
        ("progress_callback_user_data", c_void_p),
        ("kv_overrides", c_void_p),
        ("vocab_only", c_bool),
        ("check_tensors", c_bool),
        ("use_extra_bufts", c_bool),
        ("no_host", c_bool),
        ("no_alloc", c_bool),
        ("load_mtp", c_bool),
    ]


class llama_context_params(Structure):
    _fields_ = [
        ("n_ctx", c_uint32),
        ("n_batch", c_uint32),
        ("n_ubatch", c_uint32),
        ("n_seq_max", c_uint32),
        ("n_rs_seq", c_uint32),
        ("n_outputs_max", c_uint32),
        ("n_outputs_max_per_seq", c_uint32),
        ("n_threads", c_int32),
        ("n_threads_batch", c_int32),
        ("ctx_type", c_int),
        ("rope_scaling_type", c_int),
        ("pooling_type", c_int),
        ("attention_type", c_int),
        ("flash_attn_type", c_int),
        ("rope_freq_base", c_float),
        ("rope_freq_scale", c_float),
        ("yarn_ext_factor", c_float),
        ("yarn_attn_factor", c_float),
        ("yarn_beta_fast", c_float),
        ("yarn_beta_slow", c_float),
        ("yarn_orig_ctx", c_uint32),
        ("cb_eval", EVAL_CALLBACK),
        ("cb_eval_user_data", c_void_p),
        ("type_k", c_int),
        ("type_v", c_int),
        ("moe_cache_size", c_size_t),
        ("moe_cache_cpu_share", c_float),
        ("abort_callback", c_void_p),
        ("abort_callback_data", c_void_p),
        ("embeddings", c_bool),
        ("offload_kqv", c_bool),
        ("no_perf", c_bool),
        ("op_offload", c_bool),
        ("swa_full", c_bool),
        ("kv_unified", c_bool),
        ("samplers", c_void_p),
        ("n_samplers", c_size_t),
        ("ctx_other", c_void_p),
    ]


class llama_sampler_chain_params(Structure):
    _fields_ = [("no_perf", c_bool)]


class ggml_tensor_head(Structure):
    """The leading fields of struct ggml_tensor: enough to read a tensor's type and shape."""

    _fields_ = [
        ("type", c_int),
        ("buffer", c_void_p),
        ("ne", c_int64 * GGML_MAX_DIMS),
        ("nb", c_size_t * GGML_MAX_DIMS),
    ]


def _bind(lib, name, restype, *argtypes):
    fn = getattr(lib, name)
    fn.restype = restype
    fn.argtypes = list(argtypes)
    return fn


class Lib:
    """The loaded shared libraries, with typed entry points as attributes."""

    def __init__(self, lib_dir: str):
        if sys.platform == "win32":
            os.add_dll_directory(lib_dir)
            # ggml loads its backends with plain LoadLibraryW, which ignores add_dll_directory,
            # so ggml-cuda.dll would not find the CUDA runtime ./init.sh puts next to it. Load
            # that runtime by full path first (cuBLASLt before cuBLAS, which imports it): the
            # backend's imports then resolve to these modules, not to a system CUDA install.
            self._cuda_runtime = [
                ctypes.WinDLL(path)
                for pattern in ("cudart64_*.dll", "cublasLt64_*.dll", "cublas64_*.dll")
                for path in sorted(glob.glob(os.path.join(lib_dir, pattern)))
            ]
            names = ("ggml-base.dll", "ggml.dll", "llama.dll")
        elif sys.platform == "darwin":
            names = ("libggml-base.dylib", "libggml.dylib", "libllama.dylib")
        else:
            names = ("libggml-base.so", "libggml.so", "libllama.so")
        mode = getattr(ctypes, "RTLD_GLOBAL", 0)
        base, ggml, llama = (ctypes.CDLL(os.path.join(lib_dir, n), mode=mode) for n in names)
        self.lib_dir = lib_dir

        b = lambda *a: _bind(llama, *a)  # noqa: E731
        p = c_void_p
        self.ggml_backend_load_all_from_path = _bind(ggml, "ggml_backend_load_all_from_path", None, c_char_p)
        self.ggml_get_name = _bind(base, "ggml_get_name", c_char_p, p)
        self.ggml_nelements = _bind(base, "ggml_nelements", c_int64, p)
        self.ggml_is_contiguous = _bind(base, "ggml_is_contiguous", c_bool, p)
        self.ggml_backend_tensor_get = _bind(base, "ggml_backend_tensor_get", None, p, p, c_size_t, c_size_t)

        self.llama_log_set = b("llama_log_set", None, LOG_CALLBACK, p)
        self.llama_backend_init = b("llama_backend_init", None)
        self.llama_model_default_params = b("llama_model_default_params", llama_model_params)
        self.llama_context_default_params = b("llama_context_default_params", llama_context_params)
        self.llama_sampler_chain_default_params = b("llama_sampler_chain_default_params", llama_sampler_chain_params)
        self.llama_model_load_from_file = b("llama_model_load_from_file", p, c_char_p, llama_model_params)
        self.llama_model_free = b("llama_model_free", None, p)
        self.llama_init_from_model = b("llama_init_from_model", p, p, llama_context_params)
        self.llama_free = b("llama_free", None, p)
        self.llama_n_ctx = b("llama_n_ctx", c_uint32, p)
        self.llama_get_memory = b("llama_get_memory", p, p)
        self.llama_model_get_vocab = b("llama_model_get_vocab", p, p)
        self.llama_model_n_embd = b("llama_model_n_embd", c_int32, p)
        self.llama_model_n_layer = b("llama_model_n_layer", c_int32, p)
        self.llama_model_is_recurrent = b("llama_model_is_recurrent", c_bool, p)
        self.llama_model_is_hybrid = b("llama_model_is_hybrid", c_bool, p)
        self.llama_model_n_layer_swa = b("llama_model_n_layer_swa", c_int32, p)
        self.llama_model_desc = b("llama_model_desc", c_int32, p, c_char_p, c_size_t)
        self.llama_model_chat_template = b("llama_model_chat_template", c_char_p, p, c_char_p)
        self.llama_model_meta_val_str = b("llama_model_meta_val_str", c_int32, p, c_char_p, c_char_p, c_size_t)
        self.llama_vocab_n_tokens = b("llama_vocab_n_tokens", c_int32, p)
        self.llama_vocab_is_eog = b("llama_vocab_is_eog", c_bool, p, llama_token)
        self.llama_vocab_bos = b("llama_vocab_bos", llama_token, p)
        self.llama_vocab_eos = b("llama_vocab_eos", llama_token, p)
        self.llama_vocab_get_add_bos = b("llama_vocab_get_add_bos", c_bool, p)
        self.llama_tokenize = b("llama_tokenize", c_int32, p, c_char_p, c_int32, POINTER(llama_token), c_int32, c_bool, c_bool)
        self.llama_token_to_piece = b("llama_token_to_piece", c_int32, p, llama_token, POINTER(c_char), c_int32, c_int32, c_bool)

        self.llama_set_adapter_cvec = b("llama_set_adapter_cvec", c_int32, p, POINTER(c_float), c_size_t, c_int32, c_int32, c_int32)
        self.llama_memory_clear = b("llama_memory_clear", None, p, c_bool)
        self.llama_memory_seq_rm = b("llama_memory_seq_rm", c_bool, p, llama_seq_id, llama_pos, llama_pos)
        self.llama_memory_seq_pos_max = b("llama_memory_seq_pos_max", llama_pos, p, llama_seq_id)
        self.llama_state_seq_get_size_ext = b("llama_state_seq_get_size_ext", c_size_t, p, llama_seq_id, c_uint32)
        self.llama_state_seq_get_data_ext = b("llama_state_seq_get_data_ext", c_size_t, p, POINTER(c_uint8), c_size_t, llama_seq_id, c_uint32)
        self.llama_state_seq_set_data_ext = b("llama_state_seq_set_data_ext", c_size_t, p, POINTER(c_uint8), c_size_t, llama_seq_id, c_uint32)

        self.llama_batch_ext_init = b("llama_batch_ext_init", p, p)
        self.llama_batch_ext_free = b("llama_batch_ext_free", None, p)
        self.llama_batch_ext_clear = b("llama_batch_ext_clear", None, p)
        self.llama_batch_ext_add_token = b("llama_batch_ext_add_token", c_int32, p, llama_seq_id, llama_token)
        self.llama_batch_ext_set_pos = b("llama_batch_ext_set_pos", c_bool, p, c_int32, POINTER(llama_pos))
        self.llama_batch_ext_set_output_logits = b("llama_batch_ext_set_output_logits", c_bool, p, c_int32, c_bool)
        self.llama_process = b("llama_process", c_int32, p, c_int, p)
        self.llama_synchronize = b("llama_synchronize", None, p)
        self.llama_get_logits_ith = b("llama_get_logits_ith", POINTER(c_float), p, c_int32)

        self.llama_sampler_chain_init = b("llama_sampler_chain_init", p, llama_sampler_chain_params)
        self.llama_sampler_chain_add = b("llama_sampler_chain_add", None, p, p)
        self.llama_sampler_init_top_k = b("llama_sampler_init_top_k", p, c_int32)
        self.llama_sampler_init_top_p = b("llama_sampler_init_top_p", p, c_float, c_size_t)
        self.llama_sampler_init_min_p = b("llama_sampler_init_min_p", p, c_float, c_size_t)
        self.llama_sampler_init_temp = b("llama_sampler_init_temp", p, c_float)
        self.llama_sampler_init_dist = b("llama_sampler_init_dist", p, c_uint32)
        self.llama_sampler_init_greedy = b("llama_sampler_init_greedy", p)
        self.llama_sampler_init_penalties = b("llama_sampler_init_penalties", p, c_int32, c_int32, c_float, c_float, c_float)
        self.llama_sampler_sample = b("llama_sampler_sample", llama_token, p, p, c_int32)
        self.llama_sampler_accept = b("llama_sampler_accept", None, p, llama_token)
        self.llama_sampler_reset = b("llama_sampler_reset", None, p)
        self.llama_sampler_free = b("llama_sampler_free", None, p)

        self.check_layout()

    def check_layout(self):
        """Fail early if the struct layouts above do not match the library."""
        c = self.llama_context_default_params()
        m = self.llama_model_default_params()
        ok = (
            0 < c.n_batch <= 1 << 20 and 0 < c.n_ubatch <= c.n_batch and c.n_seq_max == 1
            and c.yarn_ext_factor == -1.0 and c.flash_attn_type in (-1, 0, 1)
            and c.n_samplers == 0 and not c.ctx_other and not c.cb_eval
            and m.vocab_only is False and m.devices is None
        )
        if not ok:
            raise RuntimeError(
                f"libllama in {self.lib_dir} does not match the struct layouts in llama_ffi.py "
                "(written for llama.cpp b13171); reinstall with ./init.sh"
            )
