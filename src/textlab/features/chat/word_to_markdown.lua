-- A pandoc filter that fits a Word document to a chat model's context.
--
-- documents.read_docx runs it when it converts an attached document to
-- Markdown. It keeps what pandoc would leave out of the Markdown (the
-- document's title, tables with merged cells or several paragraphs in a
-- cell) and drops what a text model cannot use (the images themselves).

-- Add the text of blocks to a list of inlines, a space between blocks and
-- between the items of lists.
local function add_text(blocks, inlines)
  for _, block in ipairs(blocks) do
    if block.t == "BulletList" or block.t == "OrderedList" then
      for _, item in ipairs(block.content) do
        add_text(item, inlines)
      end
    else
      if #inlines > 0 then
        inlines:insert(pandoc.Space())
      end
      inlines:extend(pandoc.utils.blocks_to_inlines({block}))
    end
  end
  return inlines
end

-- Return a row with one cell per column, each a single line of text. The
-- text of a merged cell is in its first column and row; the others are
-- empty. `open` counts, by column, the rows a cell above still covers.
local function flat_row(row, columns, open)
  local cells = {}

  local function add_covered_cells()
    while (open[#cells + 1] or 0) > 0 do
      open[#cells + 1] = open[#cells + 1] - 1
      cells[#cells + 1] = pandoc.Cell({})
    end
  end

  for _, cell in ipairs(row.cells) do
    add_covered_cells()
    local text = pandoc.Plain(add_text(cell.contents, pandoc.Inlines({})))
    for part = 1, cell.col_span do
      open[#cells + 1] = cell.row_span - 1
      cells[#cells + 1] = pandoc.Cell(part == 1 and {text} or {})
    end
  end
  add_covered_cells()
  while #cells < columns do
    cells[#cells + 1] = pandoc.Cell({})
  end
  return pandoc.Row(cells)
end

local function flat_rows(rows, columns)
  local open, flat = {}, {}
  for _, row in ipairs(rows) do
    flat[#flat + 1] = flat_row(row, columns, open)
  end
  return flat
end

-- Markdown tables have no merged cells and one line per cell; pandoc
-- writes "[TABLE]" instead of a table that does not fit them.
function Table(element)
  local columns = #element.colspecs
  element.head.rows = flat_rows(element.head.rows, columns)
  for _, body in ipairs(element.bodies) do
    body.body = flat_rows(body.body, columns)
  end
  return element
end

-- Keep an image's description, not the link to a file inside the document.
function Image(image)
  return image.caption
end

-- pandoc reads a paragraph in Word's "Title" style as metadata, which the
-- Markdown would not show.
function Pandoc(document)
  if document.meta.title then
    document.blocks:insert(1, pandoc.Header(1, document.meta.title))
  end
  return document
end
