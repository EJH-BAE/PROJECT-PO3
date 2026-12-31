<img src="images/banner.png">

[기술 비교 문서 · Technical comparison](./COMPARISON.md) · [모델 비교 체험 · Interactive comparison](https://projectpo3.pages.dev/compare)

PO3의 대화 기본형과 코드 결합형을 KoGPT2, Pythia-70M, GPT-2, SmolLM2-135M과 같은 산식으로 비교합니다. 구조와 이론 용량, 내부 학습 기록을 구분해 제시합니다.

> [!WARNING]
> This project is in progress and may be incorrect.
> PROJECT PO3 is a personal LLM project purely for engineering and studying, results may contain errors.

> [!IMPORTANT]
> PROJECT PO3 was progressed with an ASUS TUF A14 (2025, Ryzen 7 260 / RTX 5060 Laptop 8GB GPU) to train and a MacBook Air (M2, 2022) to monitor the training.
> If the specs do not meet the requirements below, the training may not be progressed normally.
> - AMD Ryzen 7 260 (3.8Ghz+)
> - NVIDIA GeForce RTX 5060 Laptop GPU (8GB+)
> - 32GB+ RAM
> - 512GB+ SSD
> The monitoring has to be progressed on **macOS Tahoe** or newer.
> The training remote server needs WSL2 and Tailscale installed on it.
>
> **<2026. 12. 20. Changes>** <br/>
> For the laptop's lifespan, we used Ubuntu Server on a desktop and trained using a CPU. (Batch Size 16)

## Description | 설명

**PROJECT PO3** is an experimental LLM (Large Language Model) project designed to explore and study about LLM training processes. 


**PROJECT PO3**는 LLM(대형 언어 모델) 훈련 과정에 대해 탐구하고 연구하기 위해 설계된 실험적인 프로젝트입니다.

## What we aim / What we are doing | 우리가 목표로 하는 것과, 우리가 하고 있는 것

We aim to study about data and training processes of LLMs, then test and evaluate the performance of LLMs trained on different datasets. We also aim to explore the impact of various hyperparameters on the training process and model performance.

However, we are not using pre-trained models or any existing LLMs. Instead, we are training our own LLMs from scratch using Hugging Face datasets and our own training processes.

저희는 LLM의 데이터와 훈련 과정에 대해 연구하고, 다양한 데이터셋으로 훈련된 LLM의 성능을 테스트하고 평가하는 것을 목표로 합니다. 또한 다양한 하이퍼파라미터가 훈련 과정과 모델 성능에 미치는 영향을 탐구하는 것을 목표로 합니다.

허나, 저희는 사전 학습된 모델이나 기존의 LLM을 사용하지 않고, Hugging Face 데이터셋과 저희만의 훈련 과정을 사용하여 처음부터 자체 LLM을 훈련하고 있습니다.

## Training Process | 훈련 과정

Instead of low-performance training on a MacBook Air (M2, 2022 - the one I'm working on), we are using a high-performance gaming laptop (AMD Ryzen 7 260, NVIDIA GeForce RTX 5060 8GB, 32GB RAM) to train our LLMs. The training process is divided into several stages, including data preprocessing, model architecture design, training, and evaluation. 

While we were training, we decided to use some larger and more datasets and use the gaming laptop as an ssh server to train the LLMs. Datasets were authorized and allowed to be used, from Hugging Face. The gaming laptop works as a server, and we can connect to it via SSH from our MacBook Air. This allows us to train the LLMs on the gaming laptop while monitoring the training process from our MacBook Air.

저사양의 MacBook Air(M2, 2022 - 제가 작업 중인 모델)에서 저성능 훈련을 하는 대신, 저희는 고성능 게이밍 노트북(AMD Ryzen 7 260, NVIDIA GeForce RTX 5060 8GB, 32GB RAM)을 사용하여 LLM을 훈련하고 있습니다. 훈련 과정은 데이터 전처리, 모델 아키텍처 설계, 훈련 및 평가 등 여러 단계로 나뉩니다.

훈련 중에 저희는 더 크고 다양한 데이터셋을 사용하고, 게이밍 노트북을 SSH 서버로 사용하여 LLM을 훈련하기로 결정했습니다. 데이터셋은 Hugging Face에서 허가를 받고 사용할 수 있는 데이터셋입니다. 게이밍 노트북은 서버 역할을 하며, 저희는 MacBook Air에서 SSH를 통해 연결할 수 있습니다. 이를 통해 MacBook Air에서 훈련 과정을 모니터링하면서 게이밍 노트북에서 LLM을 훈련할 수 있습니다.

## Model Specs | 모델 스펙

| Specification | PO3 base | PO3 + Code |
| --- | ---: | ---: |
| Architecture | Decoder-only Transformer | Decoder-only Transformer |
| Total parameters | 84,151,040 | 89,074,560 |
| Trainable in this stage | 84,151,040 | 4,923,520 |
| Blocks | 12 | 12 frozen + 1 |
| Hidden width | 640 | 640 |
| Attention | 10 × 64 | 10 × 64 |
| FFN width | 2,560 | 2,560 |
| Context (tokens) | 1,024 | 1,024 |
| Vocabulary rows | 19,072 | 19,072 |

The base count includes 59,082,240 block parameters, 24,412,160 input and output weights, 655,360 learned position weights and 1,280 final normalization parameters. The separate code block accounts for 5.53% of the combined model. [Counting method and scope](./COMPARISON.md)

## Model training | 모델 학습

The current main branch does not include the PO3 training code, PO3 Agent source files, datasets, or model weights. The training notes above describe past experiments.

현재 main 브랜치에는 PO3 학습 코드, PO3 Agent 소스, 학습 데이터, 모델 가중치가 포함되어 있지 않습니다. 위의 학습 환경과 과정은 진행한 실험에 대한 기록입니다.

## Pre-training logs | Pre-training 로그

( The logs are started from 'EPOCH 47' due to server change )

---

[EPOCH 47] loss 2.3962 val-loss 2.6664 korean-loss 2.8215 english-loss 2.5113 <br/>
[EPOCH 48] loss 2.0440 val-loss 2.4725 korean-loss 2.4889 English-loss 2.4562
