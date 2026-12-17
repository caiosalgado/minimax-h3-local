#!/usr/bin/env python3
"""Gera vídeos do MiniMax-H3 (imagem -> vídeo de 5 s com áudio) em lote, pelo ComfyUI.

Perfil "turbo": 1344x768, 124 quadros, LoRA Turbo de 8 passos, euler/simple, shift 6/3, h264 CRF 16.

Uso:
  python gerar_h3.py --comfy ~/ComfyUI --lote lote.jsonl

O lote é um arquivo JSON Lines, um vídeo por linha:
  {"prompt": "roteiro.txt", "imagem": "quadro1.png", "seed": 42, "saida": "videos/cena1.mp4"}

"prompt" é um arquivo .txt com a descrição da cena; "imagem" vira o primeiro quadro do vídeo.
Qualquer valor do perfil pode ser trocado na linha ("width", "height", "steps", "crf", ...).
O script sobe o ComfyUI sozinho (sem interface), roda o lote inteiro e desliga no fim.
Vídeo que já existe na saída é pulado, então dá para parar e retomar.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

HOST = "127.0.0.1"
# Nomes dos arquivos como ficam nas pastas models/ do ComfyUI. Se os seus tiverem outro nome, troque aqui.
UNET = "minimax_h3_fl2va_bf16.safetensors"                  # models/diffusion_models
CLIP = "qwen3vl_32b_minimax_h3_bf16.safetensors"            # models/text_encoders
VAE_V = "minimax_h3_video_vae_fp16.safetensors"             # models/vae
VAE_A = "minimax_h3_audio_vae_fp32.safetensors"             # models/vae
LORA = "minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors"  # models/loras

TURBO = {"width": 1344, "height": 768, "length": 124, "steps": 8, "sampler": "euler",
         "scheduler": "simple", "shift_video": 6.0, "shift_audio": 3.0, "lora_strength": 1.0, "crf": 16}


def http_json(url, data=None, timeout=30):
    body = None if data is None else json.dumps(data).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"null")


def copiar_entrada(comfy, arq):
    arq = Path(arq).expanduser().resolve()
    h = hashlib.sha1(arq.read_bytes()).hexdigest()[:10]
    nome = f"h3_{arq.stem}_{h}{arq.suffix.lower()}"
    destino = comfy / "input" / nome
    if not destino.exists():
        destino.parent.mkdir(exist_ok=True)
        shutil.copy2(arq, destino)
    return nome


def montar(comfy, job, prefixo):
    job = TURBO | job
    texto = Path(job["prompt"]).expanduser().read_text(encoding="utf-8").strip()
    return {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": UNET, "weight_dtype": "default"}},
        "lora": {"class_type": "LoraLoaderModelOnly",
                 "inputs": {"model": ["unet", 0], "lora_name": LORA, "strength_model": job["lora_strength"]}},
        "shift": {"class_type": "MiniMaxH3SigmaShift",
                  "inputs": {"model": ["lora", 0], "shift_video": job["shift_video"], "shift_audio": job["shift_audio"]}},
        "clip": {"class_type": "CLIPLoader", "inputs": {"clip_name": CLIP, "type": "minimax", "device": "default"}},
        "vae_v": {"class_type": "VAELoader", "inputs": {"vae_name": VAE_V}},
        "vae_a": {"class_type": "VAELoader", "inputs": {"vae_name": VAE_A}},
        "img": {"class_type": "LoadImage", "inputs": {"image": copiar_entrada(comfy, job["imagem"])}},
        "h3": {"class_type": "MiniMaxH3ImageToVideo",
               "inputs": {"clip": ["clip", 0], "vae": ["vae_v", 0], "prompt": texto, "width": job["width"],
                          "height": job["height"], "length": job["length"], "first_frame": ["img", 0]}},
        "guider": {"class_type": "BasicGuider", "inputs": {"model": ["shift", 0], "conditioning": ["h3", 0]}},
        "sampler": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": job["sampler"]}},
        "sigmas": {"class_type": "BasicScheduler",
                   "inputs": {"model": ["shift", 0], "scheduler": job["scheduler"], "steps": job["steps"], "denoise": 1.0}},
        "noise": {"class_type": "RandomNoise", "inputs": {"noise_seed": job.get("seed", 0)}},
        "sample": {"class_type": "SamplerCustomAdvanced",
                   "inputs": {"noise": ["noise", 0], "guider": ["guider", 0], "sampler": ["sampler", 0],
                              "sigmas": ["sigmas", 0], "latent_image": ["h3", 1]}},
        "dec_v": {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["vae_v", 0]}},
        "dec_a": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["sample", 0], "vae": ["vae_a", 0]}},
        "video": {"class_type": "CreateVideo", "inputs": {"images": ["dec_v", 0], "fps": 24, "audio": ["dec_a", 0]}},
        "save": {"class_type": "SaveVideo",
                 "inputs": {"video": ["video", 0], "filename_prefix": prefixo, "format": "auto", "codec": "h264",
                            "codec.encoding": "re-encode", "codec.encoding.crf": float(job["crf"])}},
    }


def subir(comfy, python, porta):
    url = f"http://{HOST}:{porta}"
    try:
        http_json(url + "/system_stats", timeout=3)
        sys.exit(f"já existe um servidor em {url}; feche-o ou use outra --porta")
    except (urllib.error.URLError, ConnectionError, OSError):
        pass
    log = comfy / f"gerar_h3_{time.strftime('%Y%m%d-%H%M%S')}.log"
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    cmd = [python, str(comfy / "main.py"), "--listen", HOST, "--port", str(porta),
           "--disable-auto-launch", "--disable-pinned-memory", "--fp16-intermediates"]
    proc = subprocess.Popen(cmd, cwd=comfy, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env)
    t0 = time.time()
    while True:
        if proc.poll() is not None:
            sys.exit(f"o ComfyUI fechou (código {proc.returncode}); veja {log}")
        try:
            http_json(url + "/system_stats", timeout=3)
            print(f"ComfyUI no ar em {time.time() - t0:.0f} s", flush=True)
            return proc, url, log
        except (urllib.error.URLError, ConnectionError, OSError):
            if time.time() - t0 > 300:
                proc.kill()
                sys.exit(f"o ComfyUI não subiu em 5 min; veja {log}")
            time.sleep(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy", required=True, help="pasta do ComfyUI")
    ap.add_argument("--lote", required=True, help="arquivo .jsonl")
    ap.add_argument("--python", default=sys.executable, help="python do ambiente do ComfyUI")
    ap.add_argument("--porta", type=int, default=8390)
    ap.add_argument("--timeout", type=int, default=5400, help="segundos por vídeo")
    a = ap.parse_args()
    comfy = Path(a.comfy).expanduser().resolve()
    lote = Path(a.lote).expanduser().resolve()
    jobs = [json.loads(l) for l in lote.read_text(encoding="utf-8").splitlines() if l.strip()]
    proc, url, log = subir(comfy, a.python, a.porta)
    try:
        for job in jobs:
            out = Path(job["saida"]).expanduser()
            if out.exists():
                continue
            t1 = time.time()
            prefixo = f"h3/{out.stem}_{uuid.uuid4().hex[:6]}"
            try:
                pid = http_json(url + "/prompt", {"prompt": montar(comfy, job, prefixo),
                                                  "client_id": uuid.uuid4().hex})["prompt_id"]
                while True:
                    if proc.poll() is not None:
                        raise RuntimeError(f"o ComfyUI caiu; veja {log}")
                    hist = http_json(f"{url}/history/{pid}")
                    if pid in hist:
                        st = hist[pid].get("status", {})
                        if st.get("status_str") == "error":
                            raise RuntimeError(json.dumps(st.get("messages", []), ensure_ascii=False)[:1500])
                        if st.get("completed"):
                            break
                    if time.time() - t1 > a.timeout:
                        raise RuntimeError(f"passou de {a.timeout} s")
                    time.sleep(3)
                achados = sorted((comfy / "output" / "h3").glob(f"{Path(prefixo).name}*.mp4"),
                                 key=lambda p: p.stat().st_mtime)
                if not achados:
                    raise RuntimeError("terminou, mas o mp4 não apareceu em output/h3")
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(achados[-1], out)
                print(f"{time.strftime('%H:%M:%S')} OK {out.name} ({(time.time() - t1) / 60:.1f} min)", flush=True)
            except Exception as e:
                print(f"{time.strftime('%H:%M:%S')} FALHOU {out.name}: {e}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
