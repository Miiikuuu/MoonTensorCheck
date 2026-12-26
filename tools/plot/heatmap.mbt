// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy's comparator/util.py build_heatmaps. Stack the
// leading dimensions into rows. Pool large regions to bound the SVG size.

///|
priv struct Bin {
  mut size : Int32
  mut failures : Int32
  mut value : Double
  mut index : Int32
  mut magnitude : Double
}

///|
fn Bin::new() -> Bin {
  { size: 0, failures: 0, value: 0, index: -1, magnitude: 0, }
}

///|
fn Bin::add(self : Bin, point : @mtc.ElementError, value : Double) -> Unit {
  self.size += 1
  if !point.passed {
    self.failures += 1
  }
  if self.index < 0 ||
    value > self.value ||
    (value.is_nan() && !self.value.is_nan()) {
    self.value = value
    self.index = point.index
    self.magnitude = point.reference.abs()
  }
}

///|
fn scaled(index : Int32, bins : Int32, size : Int32) -> Int32 {
  (index.to_int64() * bins.to_int64() / size.to_int64()).to_int()
}

///|
let palette : ReadOnlyArray[String] = [
  "#e9f3f5", "#c0e9e4", "#8ed5cf", "#58bcb9", "#2a9caa", "#197e99", "#1b6084", "#1c456d",
  "#122952",
]

///|
fn color(value : Double, maximum : Double) -> String {
  if value.is_nan() {
    "#8a43a5"
  } else if value.is_inf() {
    "#f3b44d"
  } else if value == 0 {
    palette[0]
  } else {
    palette[1 + (value / maximum * 8).to_int().min(7)]
  }
}

///|
fn heat_panel(
  out : StringBuilder,
  view : @mtc.ErrorView,
  relative : Bool,
  rows : Int32,
  columns : Int32,
  height : Int32,
  width : Int32,
  cells : Array[Bin],
  extent : Extent,
) -> Unit {
  let tolerance = if relative { view.rtol } else { view.atol }
  let note = if view.count == 0 {
    "Empty tensor"
  } else if height == rows && width == columns {
    "Grid  \{rows} × \{columns}"
  } else {
    "\{rows} × \{columns} → \{height} × \{width} blocks"
  }
  panel(out, relative, tolerance, note)
  extent.label(out, view.shape)
  if cells.is_empty() {
    out.write_string(
      (
        #|<text x="80" y="135" class="muted">No elements to display</text></g>
      ),
    )
    return
  }
  for i, fill in palette {
    out.write_string(
      (
        $|<rect x="\{868 + i * 21}" y="143" width="21" height="12" fill="\{fill}"/>
      ),
    )
  }
  out.write_string(
    (
      #|<text x="868" y="175" class="axis">0</text>
      $|<text x="1057" y="175" class="axis" text-anchor="end">\{number(extent.max)}</text>
    ),
  )
  for r in 0..<height {
    let y = 51 + r * 148 / height
    let h = 51 + (r + 1) * 148 / height - y
    if height <= 6 || r == 0 || r == height - 1 {
      let label = if r == height - 1 { rows - 1 } else { r }
      out.write_string(
        (
          $|<text x="91" y="\{y + h/2 + 4}" text-anchor="end" class="axis">\{label}</text>
        ),
      )
    }
    for c in 0..<width {
      let bin = cells[r * width + c]
      let x = 100 + c * 720 / width
      let w = 100 + (c + 1) * 720 / width - x
      if r == 0 && (width <= 16 || c == 0 || c == width - 1) {
        let label = if c == width - 1 { columns - 1 } else { c }
        out.write_string(
          (
            $|<text x="\{x+w/2}" y="222" text-anchor="middle" class="axis">\{label}</text>
          ),
        )
      }
      let fill = color(bin.value, extent.max)
      let border = if bin.failures > 0 { "#d53f32" } else { "#ffffff" }
      let line = if bin.failures > 0 {
        2
      } else if w >= 20 && h >= 20 {
        1
      } else {
        0
      }
      let peak = coordinates(bin.index, view.shape)
      out.write_string(
        (
          $|<rect class="cell" x="\{x}" y="\{y}" width="\{w}" height="\{h}" fill="\{fill}" stroke="\{border}" stroke-width="\{line}" data-count="\{bin.size}" data-failed="\{bin.failures}" data-index="\{bin.index}" data-error="\{bin.value}"><title>\{peak} · error \{bin.value} · \{bin.failures} / \{bin.size} failed</title></rect>
        ),
      )
      if w >= 70 && h >= 26 {
        let text = number(bin.value)
        let ink = if bin.value.is_nan() ||
          (bin.value.is_finite() && bin.value > extent.max * 0.48) {
          "#ffffff"
        } else {
          "#142c40"
        }
        if text.length() * 7 <= w - 4 {
          out.write_string(
            (
              $|<text x="\{x+w/2}" y="\{y+h/2+4}" text-anchor="middle" class="axis" style="fill:\{ink}" pointer-events="none">\{text}</text>
            ),
          )
        }
      }
    }
  }
  out.write_string("</g>")
}

///|
/// Render absolute and relative error in a standalone SVG. Each row spans
/// the final axis. A block contains its peak error, with NaN taking priority
/// over infinity and infinity over finite values. No input payload is copied.
pub fn heatmap(
  view : @mtc.ErrorView,
  context~ : String = "Reference order",
) -> String {
  let rank = view.shape.length()
  let columns = if rank == 0 { 1 } else { view.shape[rank - 1] }
  let rows = if view.count == 0 { 0 } else { view.count / columns }
  let width = columns.min(96)
  let height = rows.min(24)
  let absolute = Array::makei(width * height, _ => Bin::new())
  let relative = Array::makei(width * height, _ => Bin::new())
  let a = Extent::new()
  let r = Extent::new()
  view.each(point => {
    let x = scaled(point.index % columns, width, columns)
    let y = scaled(point.index / columns, height, rows)
    let i = y * width + x
    a.add(point.abs_diff, point.index)
    r.add(point.rel_diff, point.index)
    absolute[i].add(point, point.abs_diff)
    relative[i].add(point, point.rel_diff)
  })
  let out = header(view, context, "ERROR MAPS")
  heat_panel(out, view, false, rows, columns, height, width, absolute, a)
  heat_panel(out, view, true, rows, columns, height, width, relative, r)
  footer(
    out, "Rows stack the leading axes. Columns follow the last axis. A red outline marks at least one elementwise failure.",
    "Block peak, linear scale. Purple = NaN, amber = Inf. Hover for the peak coordinate and failure count.",
  )
}
