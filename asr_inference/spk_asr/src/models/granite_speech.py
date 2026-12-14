"""IBM Granite Speech (3.3 / 4.0 / 4.1 / 5.0 and fine-tunes) via transformers.

Follows the HF model cards: AutoProcessor + AutoModelForSpeechSeq2Seq, chat-template prompt containing
<|audio|>, 16 kHz mono input, greedy decoding, strip the prompt tokens before decoding.
Works with a full HF checkpoint dir, or a PEFT/LoRA adapter dir (adapter_config.json).
"""
import json
import logging
import os
from typing import List, Optional

import numpy as np
import torch

from .base import BaseASR

log = logging.getLogger(__name__)
DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


class GraniteSpeech(BaseASR):
    def __init__(self, name, model_path, base_model: Optional[str] = None, prompt="<|audio|>transcribe the speech.",
                 system_prompt: Optional[str] = None, device="cuda", dtype="bfloat16", batch_size=8,
                 generate=None, **kwargs):
        super().__init__(name, batch_size)
        from ..torchaudio_shim import install_if_needed
        install_if_needed()  # NGC/custom torch builds: libtorchaudio.so may not load
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        if device.startswith("cuda") and not torch.cuda.is_available():
            log.warning("CUDA not available -> CPU/float32")
            device, dtype = "cpu", "float32"
        self.device, self.dtype = torch.device(device), DTYPES[dtype]

        adapter_cfg = os.path.join(model_path, "adapter_config.json")
        if os.path.exists(adapter_cfg):  # LoRA / PEFT adapter
            from peft import PeftModel
            base = base_model or json.load(open(adapter_cfg)).get("base_model_name_or_path")
            log.info("PEFT adapter %s on base %s", model_path, base)
            self.model = AutoModelForSpeechSeq2Seq.from_pretrained(base, torch_dtype=self.dtype)
            self.model = PeftModel.from_pretrained(self.model, model_path).merge_and_unload()
            proc_src = model_path if os.path.exists(os.path.join(model_path, "preprocessor_config.json")) else base
        else:
            self.model = AutoModelForSpeechSeq2Seq.from_pretrained(model_path, torch_dtype=self.dtype)
            proc_src = model_path
        self.processor = AutoProcessor.from_pretrained(proc_src)
        self.tokenizer = self.processor.tokenizer
        self.tokenizer.padding_side = "left"     # decoder-only LLM: pad on the left for batched generate
        self.model.to(self.device).eval()

        if "<|audio|>" not in prompt:
            prompt = "<|audio|>" + prompt
        chat = ([{"role": "system", "content": system_prompt}] if system_prompt else []) + \
               [{"role": "user", "content": prompt}]
        self.prompt = self.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        log.info("[%s] prompt: %r", name, self.prompt)
        self.gen_kwargs = dict(generate or {})

    def _run(self, audios):
        wavs = [torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)) for a in audios]
        inputs = self.processor([self.prompt] * len(wavs), wavs if len(wavs) > 1 else wavs[0],
                                device="cpu", return_tensors="pt", padding=True).to(self.device)
        # mel features on CPU: some containers ship a stub cuFFT ("cuFFT error: unknown error 50")
        if "input_features" in inputs:
            inputs["input_features"] = inputs["input_features"].to(self.dtype)
        out = self.model.generate(**inputs, **self.gen_kwargs)
        new = out[:, inputs["input_ids"].shape[-1]:]
        return [t.strip() for t in self.tokenizer.batch_decode(new, add_special_tokens=False, skip_special_tokens=True)]

    @torch.inference_mode()
    def transcribe(self, audios: List[np.ndarray], sample_rate: int) -> List[str]:
        assert sample_rate == 16000, "Granite Speech expects 16 kHz"
        try:
            return self._run(audios)
        except Exception as e:  # some processor versions don't batch audio -> fall back to one by one
            if len(audios) == 1:
                raise
            log.warning("batched inference failed (%s); falling back to batch_size=1", e)
            self.batch_size = 1
            return [self._run([a])[0] for a in audios]
