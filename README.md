# Vídeos com o MiniMax-H3 em casa

Este guia mostra como gerar vídeos curtos (5 s, com áudio) no MiniMax-H3, a partir de uma imagem e de um texto, rodando local na sua GPU NVIDIA com o ComfyUI.

## 1. Do que você precisa

- **GPU NVIDIA com 16 GB de VRAM ou mais.**
  - Testado numa RTX 4090 (24 GB) e numa RTX 4070 Ti SUPER (16 GB), com os pesos completos em BF16.
  - Com 12 GB ou menos é bem difícil. Só tente com pesos quantizados (fp8/GGUF), se houver para o H3, e aceitando perda de qualidade.
- **Bastante RAM.** O codificador de texto é um Qwen3-VL de 32B em BF16. Quando a VRAM não basta, o ComfyUI joga parte dele para a RAM. Conte com 64 GB ou mais.
- **Disco:** uns 150 GB livres para os pesos, de preferência em SSD.
- **Sistema:** Linux ou Windows, com o driver NVIDIA atualizado.

## 2. Instalar o ComfyUI

Use uma versão recente, que já tem os nós do H3 (`MiniMaxH3ImageToVideo`, `MiniMaxH3SigmaShift`).

```bash
git clone https://github.com/comfyanonymous/ComfyUI
cd ComfyUI
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

No Windows, o mais fácil é o ComfyUI Desktop ou o pacote portátil.

## 3. Baixar os modelos

O jeito mais simples é abrir o ComfyUI (`python main.py`) e ir em **Templates → Video → MiniMax H3 (image to video)**. O template mostra os arquivos que faltam e baixa cada um para a pasta certa.

Os arquivos ficam assim:

| Arquivo | Pasta |
|---|---|
| `minimax_h3_fl2va_bf16.safetensors` | `models/diffusion_models/` |
| `qwen3vl_32b_minimax_h3_bf16.safetensors` | `models/text_encoders/` |
| `minimax_h3_video_vae_fp16.safetensors` | `models/vae/` |
| `minimax_h3_audio_vae_fp32.safetensors` | `models/vae/` |
| `minimax_h3_fl2v_turbo_8step_v1.0_768p_comfyui_bf16.safetensors` | `models/loras/` |

Onde baixar:
- **Pesos do H3:** https://huggingface.co/Comfy-Org/MiniMax-H3. O modelo original está em https://huggingface.co/MiniMaxAI/MiniMax-H3.
- **LoRA Turbo de 8 passos:** https://huggingface.co/lightx2v/Minimax-h3-Turbo. O workflow oficial está em https://github.com/ModelTC/Minimax-H3-Turbo.

Se os nomes dos arquivos mudarem numa versão nova, troque no script ou nos nós.

Doc do ComfyUI sobre o H3: https://docs.comfy.org/tutorials/video/minimax/minimax-h3

## 4. As configurações que funcionam

Foi a melhor combinação num teste comparando 10 opções (resolução, passos, ampliadores e refino de rosto):

| Parâmetro | Valor |
|---|---|
| Resolução | **1344×768** (é a resolução de treino do H3) |
| Quadros | 124 (5,17 s a 24 fps) |
| LoRA | Turbo 8 passos, força 1,0 |
| Passos | 8 |
| Sampler / scheduler | `euler` / `simple` |
| Shift | vídeo 6, áudio 3 (nó `MiniMaxH3SigmaShift`) |
| CFG | nenhum: o modelo é destilado, use `BasicGuider` |
| Saída | h264 com CRF 16 |

Tempo por vídeo de 5 s: **cerca de 5,4 min na RTX 4090 e 8,9 min na 4070 Ti SUPER.**

O que aprendemos no teste:
- **Não gere em 864×480**, que é o tamanho de prévia do template. Nesse tamanho o rosto se desfaz e o olho vira mancha. Em 1344×768 o traço fica definido.
- **O Turbo de 8 passos ficou igual aos de 20 e 50 passos** em 1344×768, e é 3 a 5 vezes mais rápido.
- **Grave em CRF 16.** O "auto" do `SaveVideo` usa CRF 23 e borra linha fina.
- **Ampliar depois não salva rosto ruim.** SeedVR2 muda o desenho (tom de pele, cor dos olhos), e o Real-ESRGAN só limpa a borda.
- **Para o rosto não mudar ao longo do vídeo:** use planos mais fechados, uma ação por vídeo e pouco giro de cabeça. Rosto pequeno no quadro é o pior caso do modelo.
- **A imagem inicial** é redimensionada para o tamanho do vídeo, então mande na proporção 16:9 e com boa resolução.

### Pela interface do ComfyUI

No template do H3:
1. Mude o tamanho para 1344×768.
2. Coloque um `LoraLoaderModelOnly` com o LoRA Turbo entre o `UNETLoader` e o resto.
3. Ajuste 8 passos, `euler`, `simple` e o shift 6/3.
4. No `SaveVideo`, escolha h264 com CRF 16.

## 5. Em lote, com o script (`gerar_h3.py`)

Tem um exemplo de lote em `exemplo-lote.jsonl`.

O script sobe o ComfyUI sem interface, gera todos os vídeos de uma lista e desliga no fim. Vídeo que já existe é pulado, então dá para parar e continuar depois.

1. Para cada vídeo, prepare **uma imagem** (o primeiro quadro) e **um .txt** com a descrição da cena: o que acontece, o movimento da câmera e, se quiser, falas e sons.
2. Monte o `lote.jsonl`, com uma linha por vídeo:
   ```json
   {"prompt": "cenas/cena1.txt", "imagem": "cenas/cena1.png", "seed": 42, "saida": "videos/cena1.mp4"}
   {"prompt": "cenas/cena2.txt", "imagem": "cenas/cena2.png", "seed": 42, "saida": "videos/cena2.mp4"}
   ```
   Trocar a `seed` dá outra versão da mesma cena.
3. Rode com o Python do ambiente do ComfyUI:
   ```bash
   python gerar_h3.py --comfy ~/ComfyUI --lote lote.jsonl
   ```
   Cada vídeo imprime `OK` ou `FALHOU` com o motivo. O log do ComfyUI fica na pasta dele.

Qualquer parâmetro pode ser trocado numa linha do lote, por exemplo `"width": 864, "height": 480` para uma prévia rápida.

## 6. Se der problema

- **Falta de memória (OOM):**
  - feche o que estiver usando a GPU (navegador, jogos);
  - confira se a RAM está sobrando;
  - como último recurso, gere uma prévia em 864×480 para validar o prompt, e só depois gere em 1344×768.
- **Nó `MiniMaxH3...` não encontrado:** atualize o ComfyUI.
- **Arquivo de modelo não encontrado:** confira se o nome no script bate com o arquivo dentro de `models/`.
- **O primeiro vídeo demora mais:** é normal, ele carrega os modelos. Os seguintes, no mesmo lote, aproveitam o servidor aberto.
