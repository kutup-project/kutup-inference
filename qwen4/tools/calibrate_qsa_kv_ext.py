"""Worker extension used by calibrate_qsa_kv.py to record exact post-RoPE K/V stats per QSA layer."""
import os
import torch


class QSACalWorkerExt:
    def start_cal(self):
        from vllm.models.qwen4_exp.amd import qsa_indexer as qi

        self._cal_active = True
        self._cal_num_layers = int(os.environ.get("QSA_CAL_NUM_LAYERS", "10"))
        self._cal_idx = 0
        self._cal_stats = {
            i: {"k_max": 0.0, "v_max": 0.0, "k_p9999": 0.0, "v_p9999": 0.0, "calls": 0}
            for i in range(self._cal_num_layers)
        }
        orig_fn = qi.qsa_prepare
        self._cal_orig_fn = orig_fn

        def _wrapped(*args, **kwargs):
            ret = orig_fn(*args, **kwargs)
            if self._cal_active:
                main_kv = kwargs.get("main_kv_cache", None)
                main_slots = kwargs.get("main_slot_mapping", None)
                if main_kv is not None and main_slots is not None and main_slots.numel() > 0:
                    valid = main_slots[main_slots >= 0].long()
                    if valid.numel() > 0:
                        slot = self._cal_idx % self._cal_num_layers
                        self._cal_idx += 1
                        st = self._cal_stats[slot]
                        # main_kv is [num_blocks, page_size, num_kv_heads, 2 * head_dim]
                        flat = main_kv.reshape(-1, main_kv.shape[-2], main_kv.shape[-1])
                        kv_vals = flat[valid]
                        D = kv_vals.shape[-1] // 2
                        kf = kv_vals[..., :D].detach().float().abs().reshape(-1)
                        vf = kv_vals[..., D:].detach().float().abs().reshape(-1)
                        st["k_max"] = max(st["k_max"], float(kf.max().item()))
                        st["v_max"] = max(st["v_max"], float(vf.max().item()))
                        if kf.numel() > 262144:
                            step = kf.numel() // 262144
                            kf = kf[::step]
                            vf = vf[::step]
                        st["k_p9999"] = max(st["k_p9999"], float(torch.quantile(kf, 0.9999).item()))
                        st["v_p9999"] = max(st["v_p9999"], float(torch.quantile(vf, 0.9999).item()))
                        st["calls"] += 1
            return ret

        qi.qsa_prepare = _wrapped
        return True

    def finish_cal(self):
        from vllm.models.qwen4_exp.amd import qsa_indexer as qi

        self._cal_active = False
        if hasattr(self, "_cal_orig_fn"):
            qi.qsa_prepare = self._cal_orig_fn
        return {str(k): v for k, v in self._cal_stats.items()}
