#import "@preview/cetz:0.3.4": canvas, draw

// RAG pipeline: query -> retriever (searching an index) -> retrieved passage
// -> reader LLM -> grounded answer with a citation. Same monochrome style as
// agent-architecture.typ.
#let rag-pipeline(width: 100%) = {
  let ink = luma(18%)
  let muted = luma(42%)
  let line-w = 0.7pt

  let arrow = (end: "stealth", fill: ink, scale: 0.55)

  // A labelled box; `title` is the small-caps heading, `note` the muted detail.
  let node(from, to, title, note: none, solid: false) = {
    import draw: *
    rect(from, to, radius: 0.12, fill: if solid { ink } else { white }, stroke: line-w + ink)
    content(
      ((from.at(0) + to.at(0)) / 2, (from.at(1) + to.at(1)) / 2),
      align(center, {
        set text(fill: if solid { white } else { ink })
        text(size: 0.88em, smallcaps(text(weight: "bold", title)))
        if note != none {
          linebreak()
          text(fill: if solid { luma(85%) } else { muted }, size: 0.8em, emph(note))
        }
      }),
    )
  }

  // A database cylinder centred on `x`, spanning `top` to `bottom`.
  let cylinder(x, top, bottom, w, body) = {
    import draw: *
    let ry = 0.18
    let style = (fill: white, stroke: line-w + ink)
    circle((x, bottom), radius: (w / 2, ry), ..style)
    rect((x - w / 2, bottom), (x + w / 2, top), fill: white, stroke: none)
    line((x - w / 2, top), (x - w / 2, bottom), stroke: line-w + ink)
    line((x + w / 2, top), (x + w / 2, bottom), stroke: line-w + ink)
    circle((x, top), radius: (w / 2, ry), ..style)
    content((x, (top + bottom) / 2 - 0.1), body)
  }

  let fig = canvas(length: 1cm, {
    import draw: *

    node((0, 0.8), (3.6, -0.8), [Query], note: [What's the API rate \ limit on the Pro plan?])
    line((3.7, 0), (4.5, 0), mark: arrow, stroke: line-w + ink)

    node((4.6, 0.6), (7, -0.6), [Retriever], solid: true)
    line((5.4, -0.6), (5.4, -1.5), mark: arrow, stroke: line-w + ink)
    line((6.2, -1.5), (6.2, -0.6), mark: arrow, stroke: line-w + ink)
    content((5.3, -1.05), anchor: "east", text(fill: muted, size: 0.75em, emph[search]))
    content((6.3, -1.05), anchor: "west", text(fill: muted, size: 0.75em, emph[top-$k$]))
    cylinder(5.8, -1.7, -3.1, 2.6, align(center, {
      text(size: 0.88em, smallcaps(text(weight: "bold")[Index]))
      linebreak()
      text(fill: muted, size: 0.8em, emph[docs, wikis, tickets])
    }))
    line((7.1, 0), (7.9, 0), mark: arrow, stroke: line-w + ink)

    // retrieved passage, drawn as a small stack of pages
    rect((8.15, 1.45), (13.15, -1.15), radius: 0.06, fill: white, stroke: line-w + ink)
    rect((8, 1.3), (13, -1.3), radius: 0.06, fill: white, stroke: line-w + ink)
    content((10.5, 0), box(width: 4.5cm, {
      set par(justify: false, leading: 0.5em)
      set text(size: 0.8em, fill: ink)
      [Pro plan: *1,000 requests per minute*, raised from 600 on 1 Dec 2026.]
      v(0.3em)
      text(fill: muted, emph[[1] API docs --- Rate limits])
    }))
    line((13.1, 0), (13.9, 0), mark: arrow, stroke: line-w + ink)

    node((14, 0.6), (16.4, -0.6), [Reader], note: [LLM], solid: true)
    line((16.5, 0), (17.3, 0), mark: arrow, stroke: line-w + ink)

    node((17.4, 0.8), (20.6, -0.8), [Answer], note: [1,000 requests \ per minute [1]])
  })

  block(width: width, align(center, fig))
}
