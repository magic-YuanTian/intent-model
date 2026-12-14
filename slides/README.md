# Slides

Source of the deck "Ambiguity detection for text-to-SQL" (December 2026).

- `project/deck.json`: slide order and sections.
- `project/deck.css`: shared styles.
- `project/slides/<id>.html`: one slide per file, with speaker notes in `<aside>`.
- `render.py`: local preview (needs Playwright; `CHROME=<path to chrome> python render.py` writes `preview6.html` and `shots/*.png`).
- `to_pptx.py`: editable .pptx from the rendered slides (text boxes, shapes, native tables); `CHROME=<path> python to_pptx.py`.

Every number on the slides comes from `ext_table.py` (440 and 100 test questions), `rebuild_model.py report` (LLM used offline)
and the sections of `RECIPE.md` dated 2026-12-11 and 2026-12-12. The worked example uses stored features of the final model
(`.cache/ext440_ours_EL10.pkl`).
