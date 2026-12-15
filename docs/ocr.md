# OCR

OCR reads the text in scans, photos and PDFs: the text in reading order,
with headings, tables, formulas and figures, and keeps where each part
sits on the page. You get it back as plain text, Word, Markdown, a
searchable PDF and more.

Everything runs on the University's computing cluster. Your documents are
never sent to outside services such as Adobe, Google or Amazon.

## Quick start

1. Keep **Standard** and drop a PDF or an image on the form, or a ZIP of
   many.
2. Press **Read the document**.

The job runs in the background; you can leave the page and come back. When
it is done, the record shows each page beside the text read from it, and
the downloads.

## What it reads

PDF, PNG, JPG, BMP and TIFF files, or a ZIP of them. A ZIP is read as a
batch (see [A batch](#a-batch)).

## How it reads

There is no engine or language to choose. Each page is looked at first:

- **A page with its own text**, as in a PDF made on a computer, is read
  from that text, at once and exactly.
- **A scan or a photo** is read by a recognition model (PaddleOCR-VL, 109
  languages), which also finds the layout: titles, text, tables, figures,
  formulas, headers and footers, seals and check boxes. Tables become real
  tables, formulas LaTeX, and figures are cut out. It takes from a few
  seconds to about a minute a page.

Pages whose own text is unusable (equations that come out as junk, a
mis-encoded font) go to the model as well.

## Options

- **Searchable PDF** (on by default): the original pages with an invisible
  layer of the text, so you can search, select and copy in any PDF reader.
  A second pass places each word; the text itself is always the one read
  above. **Language, for placing the words** helps that pass place the
  words more precisely. It is not the language of the recognition, which
  reads 109 languages by itself: the list holds the languages installed
  for placing words (English, German, French, Italian, Spanish). *Detect
  page by page* works for most documents, also ones that mix languages;
  in other languages the words are placed a little less precisely, so a
  search may highlight a wider span.
- **Highest quality**: every page goes through the recognition model, also
  pages with their own text. Best for forms and complex layouts; slower.
- **Describe figures**: a vision model describes each figure and reads the
  text in it. The descriptions are *generated*: they are not part of the
  document and are always shown apart from it. Loading the model takes
  about a minute.

## The result

- **Pages**: each page beside its text. The regions the model found are
  outlined on the page in the colour of their type, with a legend; point
  at an outline, or at a block of text, and both are marked. Click an
  outline to bring its text into view. Choose the page above it, or step
  through with the arrows.
- **Tables**: each table, with its CSV.
- **Figures**: the figures, charts and seals, with their captions and,
  when asked for, their generated descriptions.
- **Models**: which models made the result, for citation. Printed text is
  *transcribed*; figure descriptions are *generated*. The same list is in
  `models_used.txt` in the **Everything** download, and under `models` in
  the JSON.

Check boxes are shown as read: filled, empty, or with a dashed outline when
the reading is not certain. The record says how many were uncertain.

### Downloads

| Download | What it is |
|---|---|
| **Everything** (`_bundle.zip`) | All of the below in one ZIP |
| **Plain text** (`.txt`) | The text in reading order, tables as aligned columns. For text analysis or pasting |
| **Word** (`.docx`) | Headings, tables and figures, to edit or cite |
| **Markdown with figures** (`_markdown.zip`) | Markdown and an `assets/` folder of the figures. For language models and search tools |
| **Searchable PDF** (`_searchable.pdf`) | The original pages with an invisible text layer |
| **JSON with boxes** (`.json`) | Every region with its box, confidence and type, for further analysis |
| **Tables, CSV** (`_tables.zip`) | One CSV per table |

All of them come from the same result, so they agree with each other and
with the page.

## A batch

Drop a ZIP of PDFs and images. The recognition model is loaded once for all
of them, so a batch is much faster than the files one by one. The record
lists each file with its pages, how many were read from their own text,
what was found and how long it took. The download is one ZIP with a folder
per file, as in your archive, each with `document.md`, `document.txt`,
`document.docx`, `document.json`, the tables and figures, and
`document_searchable.pdf` when you asked for it. `models_used.txt` at the
top lists every model that ran in the batch.

**Cancel** stops a job at once; nothing is kept then.

## Choose an engine

**Standard** suits most documents. To compare, or for a document Standard
reads poorly, choose **Choose an engine** above the form and read it with
one engine of your choice. Each engine gives the text page by page,
without the layout, tables and figures of Standard (GLM-OCR's tables
apart), and reads every page, also pages with their own text.

| Engine | Good at | Setting |
|---|---|---|
| **EasyOCR** | Printed text in many languages, block by block; quick, and good on photos and signs | The language of the document (86) |
| **PaddleOCR** | Printed text line by line; strong on pages with several columns. It straightens skewed pages first | The language of the document (106) |
| **OlmOCR** | A whole PDF to clean Markdown, with headings, lists and equations; made for scientific papers, mostly in English | None |
| **GLM-OCR** | A vision model that reads one kind of content per run: text, tables or figures; best for complex layouts | What to read: *Text*, *Table* or *Figure Recognition* |

GLM-OCR runs on the session's language model server; while that is not
running, it is shown switched off. Each engine is loaded when its job
starts, which can take a minute.

**The result** shows each page beside its text. The blocks (EasyOCR) or
lines (PaddleOCR) the engine found are outlined on the page; point at an
outline or a line and both are marked, and click an outline to bring its
line into view. PaddleOCR's page is shown as it read it, straightened.
GLM-OCR's tables are shown as tables, each with a CSV, and its text and
OlmOCR's are shown with their headings and lists. OlmOCR reads the whole
document at once, so its result is one text, without pages. **Copy**
copies a page's text.

The downloads: **Everything** (a ZIP with the text and the engine's result
for each page, and a CSV of each table), the **Plain text**, and the
engine's result as **JSON** (OlmOCR: its own record, as JSON Lines).

A ZIP is read as a batch with the engine loaded once; the record lists
each file with its pages, characters and time, and the download is one
ZIP with a folder per file.

## Historic handwriting

For handwritten historical German documents, such as Kurrent from the 19th
century or medieval manuscripts. Choose **Historic handwriting** above the
form, drop a PDF or an image (or a ZIP of them), choose the model trained
on material closest to your documents, and press **Transcribe**.

Each page's text lines are found first (kraken's baseline segmenter), then
read one by one by the model, a handwriting recognition model of the
Digital Humanities group of the University of Bern. Loading the models
takes about a minute; the first use of a model also downloads it.

| Model | Trained on | Character error rate |
|---|---|---|
| **German Kurrent, 19th century** | Mainly Swiss records, such as Federal Council minutes and parliamentary protocols | 7.7% on unseen hands (Federal Council minutes, 1848-1903) |
| **Medieval German, 14th-17th century** | The Rats- und Richtebücher, the Bullinger correspondence, the Königsfelden charters and the AAEB collections | About 14% |

**The result** shows each page beside its lines, numbered in reading
order. Each line is outlined on the page; point at an outline or a line
and both are marked, and click an outline to bring its line into view.
Below are the models used, for citation. Each line is read on its own, so
check the transcription against the page, especially for unusual hands.

The downloads: **Everything, with PAGE XML** (a ZIP with the text, the
JSON and a PAGE XML file per page, for tools such as Transkribus or
eScriptorium), the **Plain text** and the **JSON with boxes**. A ZIP is
read as a batch; the record lists each file with its pages and lines.

## Hugging Face model

Read documents with a vision-language model of your choice from
[Hugging Face](https://huggingface.co/models?pipeline_tag=image-text-to-text).
Choose **Hugging Face model** above the form, drop a PDF or an image (or a
ZIP of them), and name the model as `owner/name` or paste the link to its
page.

- It works with public models that Transformers reads directly
  (image-text-to-text), up to the size the GPU holds. Models that need
  their own code, an account or more GPU memory are refused, with the
  reason. Check a model's license before you use its output.
- The **prompt** is sent with every page. A model trained with a prompt of
  its own reads best with that one; its model card names it.
- **Most tokens per page** limits the text written for one page; a dense
  page needs about 1,000 to 2,000. Lower it if a model keeps repeating
  itself.

The model is downloaded into your own folder on first use, which can take
several minutes for a large one; your documents stay on the cluster.
**Your downloaded models** lists them with their size: **Use** puts a
model's name into the field, **Delete** removes it (it is downloaded again
on its next use). The folder counts towards your storage quota.

**The result** shows each page beside the text the model returned, as it
wrote it, and the model, its revision and the prompt, for citation. A
model can leave out or invent text: check it against the page. The
downloads: **Everything** (with `model_used.txt`), the **Plain text** and
the **JSON** with the model and prompt. A ZIP is read as a batch; the
record lists each file with its pages and characters.

## Your data

- Everything runs on the University's computing cluster, UBELIX. Your
  documents are never sent to outside services, and the models do not
  learn from them.
- Uploads, the page images made while reading, and the results are kept in
  your session's private folder on the compute node, which only your
  account can open. Uploads and page images are deleted when their job
  ends; results when you remove them or the session ends.
