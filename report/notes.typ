#import "@preview/drafting:0.2.2": *

#let draft-mode = false

#let side-note(body) = {
  if draft-mode {
    margin-note(body)
  }
}

#let note(body) = {
  if draft-mode {
    inline-note(body)
  }
}
