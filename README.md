LLM Programming — From RNNs to Pretrained LLMs

Open In Colab 이미지 표시 이미지 표시

Study log for the core building blocks of language models in PyTorch — from recurrent models to attention, Transformers, pretrained LLMs, and parameter-efficient fine-tuning.

Coursework: LLM Programming, Dept. of Computer Science, Sangmyung University (Fall 2026)

How I study

Each lab follows the course code line by line, then goes one step further:

Annotated code — what each line does, with tensor shapes ([batch, seq, dim])
Experiments — change one thing, predict the result first, then measure it
Notes in notes/ — 3-line takeaways + key equations, shapes, and masking logic
Labs
#	Topic	What gets implemented	Notebook	Status
02–04	Prerequisites	N-gram, Word2Vec, RNN, LSTM → consolidated into common/, models/	—	🚧
05	Transformer	Scaled dot-product attention · causal & padding masks · Transformer block · RNN vs LSTM vs Attention vs Transformer (samples, #params, loss curves) · BeRP dataset	Colab	🚧
06	Pretrained LLM	Tokenizer · Qwen2.5-1.5B loading · logits → next-token distribution · one-token generation by hand	Colab	⏳
07	Fine-tuning	Chat template · greedy vs sampling · SFT dataset with prompt masking (-100) · LoRA · QLoRA (4-bit NF4)	Colab	⏳
Structure
llm-programming/
├── common/       # shared package: vocab & DataLoader, training loop, sampling (temperature, top-k), device
├── models/       # rnn.py, lstm.py (+ attention.py, transformer.py from Lab 05)
├── labs/         # one notebook per lab (Colab)
├── notes/        # per-lab log: what I changed, what happened, exam points
└── data/         # git-ignored

Notebooks import the shared code as import common as cm (cm.device, cm.loader, cm.train_model, cm.generate_text, ...).

Run
Click a Colab badge above.
Add a GITHUB_TOKEN secret in Colab (🔑 sidebar) — only needed for pushing.
Run the first cell: it clones/pulls this repo, sets sys.path, mounts Drive for the Hugging Face cache, and prints the GPU.
Notes
Lab code is based on the course materials of LLM Programming (Sangmyung University). Annotations, experiments, and notes are my own; parts reconstructed without a reference are marked # [추측].
Environment: Google Colab (free tier, NVIDIA T4).
