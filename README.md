# SOVABench: A Vehicle Surveillance Action Retrieval Benchmark for Multimodal Large Language Models

Code and benchmark files for **SOVABench: A Vehicle Surveillance Action Retrieval Benchmark for Multimodal Large Language Models** (WACV 2026 Workshops).
 
[Project page](https://oriol-rabasseda.github.io/sovabench/) | [Paper](https://ieeexplore.ieee.org/document/11617731) | [arXiv](https://arxiv.org/abs/2601.04824)
 
<p align="center">
  <img src="docs/figures/Figure_1a1.png" width="760" alt="Close trunk"><br>
  <img src="docs/figures/Figure_1a2.png" width="760" alt="Open vehicle door"><br>
  <img src="docs/figures/Figure_1a3.png" width="760" alt="Start"><br>
  <img src="docs/figures/Figure_1a4.png" width="760" alt="Turn left">
</p>
<p align="center"><sub>SOVABench clips, top to bottom: close trunk, open vehicle door, start, turn left.</sub></p>
 
SOVABench is a retrieval benchmark of vehicle actions cut from the MEVA and VIRAT surveillance datasets. Its 14 actions form 7 opposite pairs (open/close trunk, start/stop, ...), and it is scored with two protocols:
 
- **Inter-pair**: each pair is one class, and a query must retrieve clips of the same pair from 9,882 clips (1,423 queries plus human-only distractors). Metric: mAP.
- **Intra-pair**: a query must retrieve its own action rather than its opposite (2,300 queries). Metric: Pair-mAP, the mean of the per-pair mAPs.
 
The repository also contains the **MLLM-to-Embedding** framework from the paper: an MLLM describes each clip, every sentence of the description is embedded with a sentence encoder, and two clips are compared by the highest cosine similarity between their sentences.
 
This README covers how to use the code. For the results and analysis, see the [project page](https://oriol-rabasseda.github.io/sovabench/) or the paper.
 
## Contents
 
- [Installation](#installation)
- [Build the clips](#build-the-clips)
- [Benchmark files](#benchmark-files)
- [Describe the clips with an MLLM](#describe-the-clips-with-an-mllm)
- [Contrastive baselines](#contrastive-baselines)
- [Evaluate](#evaluate)
- [Settings behind the paper's numbers](#settings-behind-the-papers-numbers)
- [Repository layout](#repository-layout)
- [Citation](#citation)
- [License and ethics](#license-and-ethics)
 
## Installation
 
```bash
git clone https://github.com/oriol-rabasseda/sovabench.git
cd sovabench
 
conda env create -f environment.yml
conda activate mllm-embeddings-sovabench
 
# FlashAttention: needed for MiniCPM-V, Qwen3-VL, VideoLLaMA3 and VideoChat-R1
pip install "flash-attn==2.7.4.post1" --no-build-isolation
 
# Sentence splitter used by the evaluation
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```
 
> [!IMPORTANT]
> Keep the folder name `sovabench`. The benchmark files store clip paths that start with `sovabench/datasets/...`, and the scripts that read clips resolve those paths from the folder that contains the clone.
 
## Build the clips
 
SOVABench does not redistribute videos. You download MEVA and VIRAT yourself, under their own licenses, and the scripts cut out the clips that the benchmark files point to.
 
**1. Download the source data** into `datasets/`:
 
| Folder | What goes in it |
| --- | --- |
| `datasets/VIRAT/videos_original` | VIRAT Video Dataset Release 2.0 ground videos ([download](https://viratdata.org/#getting-data)) |
| `datasets/VIRAT/viratannotations` | Clone of the [VIRAT annotations](https://gitlab.kitware.com/viratdata/viratannotations) (the scripts read its `validate` folder) |
| `datasets/MEVA/videos` | MEVA videos ([download](https://mevadata.org/index.html#getting-data)) |
| `datasets/MEVA/meva-data-repo` | Clone of the [MEVA annotations](https://gitlab.kitware.com/meva/meva-data-repo) (the scripts read `annotation/DIVA-phase-2/MEVA/kitware`) |
 
```bash
git clone https://gitlab.kitware.com/viratdata/viratannotations.git datasets/VIRAT/viratannotations
git clone https://gitlab.kitware.com/meva/meva-data-repo.git datasets/MEVA/meva-data-repo
```
 
The videos can sit in any sub-folders: each annotated video is found by its file name.
 
**2. Generate the clips.** Run these commands from the `sovabench` folder:
 
```bash
# Convert the MEVA and VIRAT annotations
python src/mllm_embeddings_sovabench/datasets/convert_yml_to_milestone_annotations.py \
    --annotation_rootdir datasets/MEVA/meva-data-repo/annotation/DIVA-phase-2/MEVA/kitware \
    --ms_ann_dir datasets/MEVA/generated_clips/Milestone_annotations/kitware
python src/mllm_embeddings_sovabench/datasets/convert_yml_to_milestone_annotations.py \
    --annotation_rootdir datasets/VIRAT/viratannotations/validate \
    --ms_ann_dir datasets/VIRAT/generated_clips/Milestone_annotations/validate
 
# Cut each annotated activity into a clip, then crop the clip around its actors
python src/mllm_embeddings_sovabench/datasets/extract_activity_clips.py \
    --input-dir datasets/MEVA/generated_clips/Milestone_annotations/kitware \
    --video-dir datasets/MEVA/videos \
    --out-dir datasets/MEVA/generated_clips
python src/mllm_embeddings_sovabench/datasets/extract_activity_clips.py \
    --input-dir datasets/VIRAT/generated_clips/Milestone_annotations/validate \
    --video-dir datasets/VIRAT/videos_original \
    --out-dir datasets/VIRAT/generated_clips
 
# Create the "drive forward" clips by playing the MEVA "reverse" clips backwards
python src/mllm_embeddings_sovabench/datasets/activity_augmentation.py \
    --video-dir datasets/MEVA/generated_clips/videos \
    --jsonl-dir datasets/MEVA/generated_clips/annotations
```
 
The cropped clips end up in `datasets/{MEVA,VIRAT}/generated_clips/videos`. The uncropped copies in `generated_clips/videos_fullsize` are not used afterwards.
 
`scripts/generate_data.sh` runs these five commands and then rebuilds the benchmark files in `datasets/`. You don't need the rebuild: the benchmark files are already in the repository.
 
## Benchmark files
 
| File | Rows | Used for |
| --- | --- | --- |
| `datasets/sovabench_interpair.tsv` | 9,882 (1,423 queries + 8,459 distractors) | Inter-pair protocol |
| `datasets/sovabench_intrapair.tsv` | 2,300 | Intra-pair protocol |
| `datasets/sovabench_interpair_queries.tsv` | 1,423 | Inter-pair protocol without distractors (supplementary material, Section C) |
| `datasets/queries_raw.tsv` | 2,922 | All vehicle-action clips before overlap filtering (an intermediate file) |
 
Each row is one clip:
 
| Column | Meaning |
| --- | --- |
| `index` | Clip ID. The same clip has the same ID in every file. |
| `prefix`, `video`, `suffix` | The clip's path is `<prefix>/<video><suffix>`, relative to the folder that contains `sovabench`. |
| `subdim` | Action class, for example `opening trunk`, or `distractor`. |
| `dim` | `vehicle`, `human_vehicle` or `distractor`. |
| `positive`, `negative` | Text of the action and of its opposite, for example `person opening trunk` and `person closing trunk`. |
| `task_type` | Always `retrieval`. |
 
## Describe the clips with an MLLM
 
Each MLLM script samples frames from every clip in a benchmark file, asks the model for a description, and saves the answers to a JSON file (`{"<index>": "<answer>", ...}`). The file is rewritten after every clip, and running the same command again skips the clips that are already done.
 
The scripts read three paths:
 
- `--base_path` is the folder that contains `sovabench`. From inside `sovabench`, that is `..`.
- `--question_path` and `--output_filepath` are relative to `--base_path`. The folder of the output file must exist.
 
Example: MiniCPM-V 4.5 with the task-aware instruction, the best inter-pair configuration in the paper.
 
```bash
mkdir -p outputs
python src/mllm_embeddings_sovabench/framework/mllm_pipeline.py \
    --base_path .. \
    --question_path sovabench/datasets/sovabench_interpair.tsv \
    --output_filepath sovabench/outputs/minicpm-v-4_5_task-aware.json \
    --model_name openbmb/MiniCPM-V-4_5 \
    --fps 1 \
    --instruction "Briefly classify the actions occurring in this video." \
    --system-prompt "You are an expert video analysis model specialized in action recognition. Focus on how subjects and objects change and move over time rather than on static appearances or backgrounds. Infer the actions by reasoning about motion, temporal progression, and interactions across the video frames."
```
 
To cover the intra-pair protocol as well, run the same command with `--question_path sovabench/datasets/sovabench_intrapair.tsv` and the same output file. The 1,358 clips that both files share are skipped, so only 942 more clips are described.
 
| Script | `--model_name` | Models in the paper |
| --- | --- | --- |
| `framework/mllm_pipeline.py` | `OpenGVLab/InternVL3_5-8B-HF` (default), `openbmb/MiniCPM-V-4_5` | InternVL3.5 8B, MiniCPM-V 4.5 |
| `framework/videollava.py` | `LanguageBind/Video-LLaVA-7B-hf` (default) | VideoLLaVA 7B |
| `framework/videollama.py` | `DAMO-NLP-SG/VideoLLaMA3-7B` (default) | VideoLlama3 7B |
| `framework/videochat.py` | `OpenGVLab/VideoChat-R1_7B` (default) | VideoChat-R1 7B |
 
All four scripts take the same options:
 
| Option | Default | Meaning |
| --- | --- | --- |
| `--base_path` | required | Folder that contains `sovabench` |
| `--question_path` | required | Benchmark file, relative to `--base_path` |
| `--output_filepath` | required | JSON file for the answers, relative to `--base_path` |
| `--model_name` | see above | Hugging Face model ID |
| `--fps` | `1` | Frames sampled per second of video (at least 2 frames per clip) |
| `--instruction` | `Describe this video.` | User instruction |
| `--system-prompt` | empty | System prompt. Empty means none, except that VideoLLaMA3 then gets `You are a helpful assistant.` |
 
`mllm_pipeline.py` loads `MiniCPM-V` models with `AutoModel`, Qwen3-VL MoE checkpoints (any `--model_name` containing `Qwen3-VL`, for example `Qwen/Qwen3-VL-30B-A3B-Instruct`) with their own class, and every other model with `AutoModelForImageTextToText`. Decoding is greedy, with at most 1,024 new tokens.
 
The paper also evaluates Gemini 2.5 Flash and Qwen3-VL 235B A22B through their APIs. This repository has no API client, but any JSON in the same `{"<index>": "<answer>"}` format can be scored with the evaluation script.
 
## Contrastive baselines
 
`framework/vision_tower_pipeline.py` embeds each sampled frame with an image encoder from Hugging Face (any model with `get_image_features`, such as CLIP, SigLIP or SigLIP2) and saves the mean frame embedding of each clip as `<index>.npy`:
 
```bash
python src/mllm_embeddings_sovabench/framework/vision_tower_pipeline.py \
    --base_path .. \
    --question_path sovabench/datasets/sovabench_interpair.tsv \
    --output_folder sovabench/outputs/siglip2-giant \
    --model_name google/siglip2-giant-opt-patch16-384 \
    --fps 1
```
 
`--output_folder` is created if it doesn't exist. The repository has no code for the other contrastive baselines in the paper (MERU, VideoCLIP, CLIP4Clip and ActionCLIP).
 
## Evaluate
 
`evaluation/metrics.py` scores a JSON of MLLM answers or a folder of `.npy` embeddings. Its paths are relative to the current folder, so run it from `sovabench`:
 
```bash
# Inter-pair protocol (mAP)
python src/mllm_embeddings_sovabench/evaluation/metrics.py \
    --results-file outputs/minicpm-v-4_5_task-aware.json \
    --question-path datasets/sovabench_interpair.tsv \
    --method easy
 
# Intra-pair protocol (Pair-mAP)
python src/mllm_embeddings_sovabench/evaluation/metrics.py \
    --results-file outputs/minicpm-v-4_5_task-aware.json \
    --question-path datasets/sovabench_intrapair.tsv \
    --method binary
 
# Inter-pair protocol without distractors
python src/mllm_embeddings_sovabench/evaluation/metrics.py \
    --results-file outputs/minicpm-v-4_5_task-aware.json \
    --question-path datasets/sovabench_interpair_queries.tsv \
    --method easy
```
 
Scores are printed as fractions (0.383 is 38.3 mAP). With `--method binary` the script prints the mAP of each of the 7 pairs, named after their first action, and their mean under `all`, which is the Pair-mAP.
 
| Option | Default | Meaning |
| --- | --- | --- |
| `--results-file` | required | JSON of answers, or a folder of `.npy` embeddings from `vision_tower_pipeline.py` |
| `--question-path` | required | Benchmark file |
| `--method` | `easy` | `easy`: inter-pair mAP. `binary`: intra-pair Pair-mAP. `twoclass`: vehicle vs. human-vehicle actions (not used in the paper). |
| `--embedder` | `Alibaba-NLP/gte-large-en-v1.5` | Sentence encoder for JSON answers (GTE-Large in the paper) |
| `--multi-sentence` / `--no-multi-sentence` | on | Embed each sentence separately and compare clips by their most similar sentences. Off: one embedding per answer. |
 
The paper also tests these sentence encoders: `all-MiniLM-L6-v2`, `google/embeddinggemma-300m`, `intfloat/multilingual-e5-large-instruct`, `Qwen/Qwen3-Embedding-0.6B` and `clip-ViT-L-14` (the CLIP text tower).
 
Every clip is compared with every other clip of the benchmark file. For the inter-pair protocol that is a 9,882 × 9,882 similarity matrix, filled in a Python loop and then sorted, so the evaluation takes a while and needs about 2.5 GB of memory.
 
## Settings behind the paper's numbers
 
- 1 frame per second (`--fps 1`), greedy decoding.
- General instruction: the scripts' default, `Describe this video.`, with no system prompt.
- Task-aware instruction: `Briefly classify the actions occurring in this video.`, with the system prompt in the example above.
- Evaluation with the defaults of `metrics.py`: GTE-Large and one embedding per sentence.
 
Results reported in the paper for the models this repository runs:
 
| Model | Instruction | Inter-pair mAP | Intra-pair Pair-mAP | Inter-pair without distractors, mAP |
| --- | --- | ---: | ---: | ---: |
| Random | | 3.4 | 50.3 | 23.7 |
| CLIP-ViT-L-14 | | 29.1 | 51.3 | 37.4 |
| SigLIP2-Giant | | 30.6 | 51.1 | 38.7 |
| InternVL3.5 8B | general | 27.7 | 51.7 | 39.4 |
| InternVL3.5 8B | task-aware | 35.4 | 52.4 | 44.2 |
| MiniCPM-V 4.5 | general | 34.4 | 52.5 | 42.2 |
| MiniCPM-V 4.5 | task-aware | **38.3** | 53.6 | **44.8** |
| VideoLLaVA 7B | general | 24.9 | 51.1 | 33.1 |
| VideoLLaVA 7B | task-aware | 27.3 | 51.0 | 35.8 |
| VideoLlama3 7B | general | 32.4 | 52.3 | 40.7 |
| VideoLlama3 7B | task-aware | 29.2 | 53.1 | 40.5 |
| VideoChat-R1 7B | general | 25.1 | 51.8 | 36.3 |
| VideoChat-R1 7B | task-aware | 31.6 | 51.9 | 42.7 |
 
The best intra-pair score in the paper, 53.9 Pair-mAP, comes from Gemini 2.5 Flash with the task-aware instruction. The paper's throughput figures were measured on NVIDIA GeForce RTX 3090 GPUs.
 
## Repository layout
 
```
sovabench/
├── datasets/                     benchmark files; the source videos go here too
├── docs/                         project page (GitHub Pages)
├── scripts/generate_data.sh      clip generation followed by a rebuild of the benchmark files
├── src/mllm_embeddings_sovabench/
│   ├── datasets/                 annotation conversion, clip extraction, distractors
│   ├── framework/                MLLM-to-Embedding and image-encoder scripts
│   └── evaluation/               mAP and Pair-mAP
└── environment.yml
```
 
## Citation
 
```bibtex
@inproceedings{sovabench2026rabasseda,
  title     = {{SOVABench}: A Vehicle Surveillance Action Retrieval Benchmark for Multimodal Large Language Models},
  author    = {Rabasseda, Oriol and Li, Zenjie and Nasrollahi, Kamal and Escalera, Sergio},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV) Workshops},
  month     = {March},
  year      = {2026},
  pages     = {95--104},
  doi       = {10.1109/WACVW68408.2026.00015}
}
```
 
## License and ethics
 
SOVABench is built from MEVA and VIRAT and inherits their ethical policies. It does not host or redistribute the original videos: it provides metadata and the scripts to rebuild the clips once you have access to the source datasets.
 
- MEVA: Creative Commons Attribution 4.0 (CC BY 4.0)
- VIRAT: VIRAT Video Dataset Usage Agreement
- SOVABench metadata (the files in `datasets/`): CC BY 4.0
 
The authors disclaim any liability for annotation inaccuracies and for any unintended or inappropriate use of SOVABench.