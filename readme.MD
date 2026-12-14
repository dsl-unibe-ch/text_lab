# Text Lab

[![DOI](https://zenodo.org/badge/github/962608065.svg)](https://doi.org/10.5281/zenodo.24969289)

<p align="center">
  <img src="src/textlab/ui/streamlit/assets/text_lab_logo.png" alt="Text Lab Logo" width="200"/>
</p>

**Text Lab** is a secure, interactive suite of advanced Artificial Intelligence and Natural Language Processing (NLP) tools designed to run directly on the University of Bern's High-Performance Computing cluster (UBELIX).

---

## Documentation & User Guide

For comprehensive instructions, tutorials, capabilities, and best practices, please visit the official User Guide:
 **[https://text-lab.dsl.unibe.ch/](https://text-lab.dsl.unibe.ch/)**

---

## Features

The application features a modular, secure architecture offering the following tools:

- **Audio Transcription:** Highly accurate multi-lingual transcription using Whisper. Includes **Speaker Diarization**, VAD pre-filtering, and dedicated support for Swiss German. Listen to the recording beside its transcript and correct what the model misheard; the downloads follow the corrections.
- **AI Chat:** A private AI assistant (powered by Ollama) that allows you to upload and interact directly with your own documents (PDFs, text, datasets).
- **Advanced OCR:** Extract text, complex tables, and layouts from images and PDFs using a choice of state-of-the-art vision models (GLM-OCR, olmOCR, PaddleOCR, EasyOCR).
  - **Historic German handwriting** (a section of the OCR page): Transcribe handwritten historical German (Kurrent, medieval hands) line by line with the handwriting models of the University of Bern's Digital Humanities group, with PAGE XML export for eScriptorium and Transkribus.
- **AI Data Visualiser:** Upload your tabular data and instruct an AI agent (via an internal MCP server) to automatically write Python code and generate interactive plots.
- **Knowledge Graph Generator:** Process collections of scientific papers using Grobid to automatically extract metadata, citations, and research topics via LLMs, visualizing them as an interactive network graph.
- **Topic Modeling:** Extract topics from raw text data using SOTA models.
- **Translation:** Translate text and documents (Word, PowerPoint, Excel, PDF) with local models while keeping their formatting.
- **Meeting Notes Generator:** Turn a meeting recording into a transcript and structured notes, each point citing the transcript lines it comes from.

---

## Privacy & Security

All models run on university hardware, in the user's own Slurm job: nothing is sent to external services such as OpenAI, Google or Anthropic. The one exception is optional and stays on university infrastructure: the Knowledge Graph can use the University of Bern's GPUStack service for topic extraction instead of the local model.

Text Lab keeps temporary user data in a private workspace per job (owner-only permissions), inside the job's `$TMPDIR`, and deletes it when the session ends. On UBELIX, Slurm also removes `$TMPDIR` at the end of every job, so the data is gone even if the session is killed.

| What | Where | Removed |
|---|---|---|
| Uploaded files and intermediate results (OCR, Chat and Visualize Data tables and charts, transcription audio, PDF pages translation sends to OCR, the table Topic Modeling hands to its worker, Grobid working copies) | Session workspace in the job's `$TMPDIR` | When the run finishes where the feature does so, and always when the session ends |
| Jobs and their results | The session's app (in memory) and its workspace | When the user removes them, or the session ends |
| Knowledge Graph output | The folder the user chooses | When the user deletes it |
| Session logs (`output.log`, `textlab.log`, `ollama.log`) | The session folder in the user's home directory (Open OnDemand) | When the user deletes the session folder |
| Custom embedding models chosen in Topic Modeling | The user's Hugging Face cache (`~/.cache/huggingface`) | When the user deletes them; these are model files, not user data |

Developers: the rules behind this, and the tests that enforce them, are described in the [developer guide](https://text-lab.dsl.unibe.ch/dev/data-handling/).

---

## Launching the App

The app is accessible via [UBELIX Open OnDemand](https://ondemand.hpc.unibe.ch/) and is available **only within the Unibe internal network (or via VPN)**.

When launching the app from the *Data Science Lab Services* menu, you can specify several parameters to tailor its execution:

- **Job Time (hours):** Specify the maximum duration for the app to be active. It will automatically terminate after this time to ensure fair resource allocation, and the session's results go with it: **Download outputs** at the top of Text Lab saves the files of all finished jobs as one ZIP, and Text Lab reminds you ten minutes before the end.
- **GPU Type:** Request a specific GPU (e.g., RTX 4090, A100).
- **SLURM Partition:** Select the `gpu` partition.
- **Quality of Service (QoS):** `job_gratis` with the gratis account; `job_gpu` with a paygo account; `job_gpu_preemptable` on the `gpu-invest` partition, where idle investor GPUs can be reclaimed at any time. Any other QoS goes in the *Custom QoS* field.
- **Email on start:** get an email when the session starts.
- **Number of GPUs:** Typically `1` is sufficient, but more can be requested if running very large LLMs in the Chat tool.

For more detailed guidelines on job submission, please refer to the [HPC Documentation](https://hpc-unibe-ch.github.io/).

---

## Repository Structure

Each feature's processing logic (backend) is separate from the pages (frontend). The [Developer Guide](https://text-lab.dsl.unibe.ch/dev/) describes the structure, testing and deployment.

- `src/textlab/features/`: backend, one package per feature (transcription, OCR, translation, ...).
- `src/textlab/common/`: backend code shared by several features.
- `src/textlab/ui/web/`: the web UI (FastAPI, Jinja2 templates and HTMX), which sessions run.
- `src/textlab/ui/streamlit/`: the Streamlit app (`Home.py` and `pages/`), the interface before it, kept as a fallback (`TEXT_LAB_UI=streamlit`).
- `deploy/container/`: Apptainer definition of the image that holds all dependencies.
- `deploy/sbatch/`: batch job templates (planned).
- `scripts/`: developer scripts, such as running the tests on a compute node.
- `tests/`: cross-cutting tests; each feature keeps its own tests in its `tests/` folder.
- `docs/`: MkDocs site with the user guide and the developer guide.
- `mkdocs_overrides/`: MkDocs template overrides
- `manifest.yml`, `form.yml`, `submit.yml.erb`, `template/`: Open OnDemand app files. `template/script.sh.erb` starts the app, through the launcher `src/textlab/ui/launch.py`.

---

## Citing Text Lab

If you use Text Lab in your research, please cite it: see
[Citing Text Lab](https://text-lab.dsl.unibe.ch/cite/) for the citation in
text and BibTeX, or use **Cite this repository** on GitHub, which reads
[`CITATION.cff`](CITATION.cff). The DOI
[10.5281/zenodo.24969289](https://doi.org/10.5281/zenodo.24969289)
always points to the latest version; each version has its own DOI on
Zenodo. Please also cite the models that made your results; Text Lab
lists them with each result.

---

## Contributors

Text Lab is developed by Ahmad Alhineidi at the Data Science Lab of the
University of Bern. Viktor Kovtun, Matteo Boi, Ana Stojiljkovic, Alexander
Kashev and David Joel Herrmann contributed to it.

---

## Support & Further Information

Maintained by the Data Science Lab (DSL) at the University of Bern.  
For support with the app, bug reports, or related NLP services, please contact: **[support.dsl@unibe.ch](mailto:support.dsl@unibe.ch)**

If you'd like to be informed about updates and changes to Text Lab, please subscribe to the following [Mailing List](https://listserv.unibe.ch/mailman/listinfo/text-lab-announcement.dsl)