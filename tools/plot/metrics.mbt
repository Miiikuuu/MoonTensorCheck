// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from the error metrics plots in Polygraphy comparator/util.py.
// Retain an actual sample at the peak of each occupied screen region.

///|
priv struct Scatter {
  extent : Extent
  slots : FixedArray[Bin?]
  cells : Array[Bin]
  mut skipped : Int32
}

///|
fn Scatter::new() -> Scatter {
  {
    extent: Extent::new(),
    slots: FixedArray::make(144 * 30, None),
    cells: [],
    skipped: 0,
  }
}

///|
fn ratio(value : Double, limit : Double) -> Double {
  if limit == 0.0 {
    0.0
  } else {
    value / limit
  }
}

///|
fn Scatter::add(
  self : Scatter,
  point : @mtc.ElementError,
  magnitude : Double,
  xmax : Double,
  error : Double,
) -> Unit {
  if !magnitude.is_finite() || !error.is_finite() {
    self.skipped += 1
    return
  }
  let x = (ratio(magnitude, xmax) * 143).to_int()
  let y = (ratio(error, self.extent.max) * 29).to_int()
  // A screen coordinate is already a bounded integer key. Keep direct
  // lookup for dense inputs and scan only occupied bins when rendering.
  let slot = y * 144 + x
  let cell = match self.slots[slot] {
    Some(existing) => existing
    None => {
      let created = Bin::new()
      self.slots[slot] = Some(created)
      self.cells.push(created)
      created
    }
  }
  cell.add(point, error)
}

///|
fn Scatter::draw(
  self : Scatter,
  out : StringBuilder,
  view : @mtc.ErrorView,
  relative : Bool,
  xmax : Double,
) -> Unit {
  let tolerance = if relative { view.rtol } else { view.atol }
  panel(
    out,
    relative,
    tolerance,
    "\{view.count-self.skipped} plotted  /  \{self.skipped} nonfinite pairs omitted",
  )
  self.extent.label(out, view.shape)
  let ymax = self.extent.max
  for i in 0..<=4 {
    let y = 194 - i * 35
    let x = 138 + i * 166
    let f = i.to_double() / 4.0
    if i == 0 || ymax > 0 {
      out.write_string(
        (
          $|<path d="M138 \{y}H802" stroke="#e0e7ef"/>
          $|<text x="126" y="\{y+4}" class="axis" text-anchor="end">\{number(ymax*f)}</text>
        ),
      )
    }
    if i == 0 || xmax > 0 {
      out.write_string(
        (
          $|<path d="M\{x} 54V194" stroke="#e0e7ef"/>
          $|<text x="\{x}" y="213" class="axis" text-anchor="middle">\{number(xmax*f)}</text>
        ),
      )
    }
  }
  out.write_string(
    (
      #|<text x="470" y="233" class="axis" text-anchor="middle">Reference magnitude |x|</text>
      #|<circle cx="874" cy="148" r="5" fill="#007e79"/><text x="890" y="153" class="muted">All elements pass</text>
      #|<circle cx="874" cy="176" r="5" fill="#c64135"/><text x="890" y="181" class="muted">Contains a failure</text>
    ),
  )
  if self.cells.is_empty() {
    out.write_string(
      (
        #|<text x="470" y="127" text-anchor="middle" class="muted">No finite points</text>
      ),
    )
  } else if tolerance <= ymax {
    let y = 194 - @math.round(ratio(tolerance, ymax) * 140).to_int()
    out.write_string(
      (
        $|<path d="M138 \{y}H802" stroke="#51627b" stroke-width="1.5" stroke-dasharray="5 4"><title>Tolerance \{tolerance}</title></path>
      ),
    )
  }
  for cell in self.cells {
    let x = 138 + @math.round(ratio(cell.magnitude, xmax) * 664).to_int()
    let y = 194 - @math.round(ratio(cell.value, ymax) * 140).to_int()
    let radius = if cell.size == 1 {
      4
    } else if cell.size <= 16 {
      5
    } else {
      6
    }
    let color = if cell.failures > 0 { "#c64135" } else { "#007e79" }
    let peak = coordinates(cell.index, view.shape)
    out.write_string(
      (
        $|<circle class="cell" cx="\{x}" cy="\{y}" r="\{radius}" fill="\{color}" fill-opacity="0.87" stroke="#fff" data-count="\{cell.size}" data-failed="\{cell.failures}" data-index="\{cell.index}" data-x="\{cell.magnitude}" data-error="\{cell.value}"><title>\{peak} · |x| \{cell.magnitude} · error \{cell.value} · \{cell.failures} / \{cell.size} failed</title></circle>
      ),
    )
  }
  out.write_string("</g>")
}

///|
/// Plot errors against absolute reference values. Each marker retains a
/// real maximum from one of at most 144 × 30 bins. Counts include all
/// finite pairs. Nonfinite coordinates are tallied outside the plot.
pub fn metrics(
  view : @mtc.ErrorView,
  context~ : String = "Reference order",
) -> String {
  let absolute = Scatter::new()
  let relative = Scatter::new()
  let mut xmax = 0.0
  view.each(point => {
    let x = point.reference.abs()
    if x.is_finite() && x > xmax {
      xmax = x
    }
    absolute.extent.add(point.abs_diff, point.index)
    relative.extent.add(point.rel_diff, point.index)
  })
  view.each(point => {
    let x = point.reference.abs()
    absolute.add(point, x, xmax, point.abs_diff)
    relative.add(point, x, xmax, point.rel_diff)
  })
  let out = header(view, context, "ERROR VS MAGNITUDE")
  absolute.draw(out, view, false, xmax)
  relative.draw(out, view, true, xmax)
  footer(
    out, "Each marker shows the largest error in its region. Color reflects all elementwise checks in that region.",
    "Both axes are linear. A dashed line shows an in-range tolerance. Hover for coordinates and counts.",
  )
}
