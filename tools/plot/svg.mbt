// SPDX-License-Identifier: Apache-2.0

///|
// All variable text goes through this boundary. Element names, attributes
// and the palette come from the renderer. SVGs do not load external assets.
fn xml(text : String, limit~ : Int32 = 1024) -> String {
  let out = StringBuilder()
  let mut used = 0
  for c in text {
    if used >= limit {
      out.write_string("…")
      break
    }
    used += 1
    match c {
      '&' => out.write_string("&amp;")
      '<' => out.write_string("&lt;")
      '>' => out.write_string("&gt;")
      '"' => out.write_string("&quot;")
      '\'' => out.write_string("&apos;")
      _ if c.to_int() < 32 || c.to_int() is (65534 | 65535) =>
        out.write_char(' ')
      _ => out.write_char(c)
    }
  }
  out.to_string()
}

///|
// Axis labels and peak callouts are compact. Tooltips use full precision.
fn number(x : Double) -> String {
  if x.is_nan() {
    return "NaN"
  }
  if x.is_inf() {
    return "Inf"
  }
  if x == 0.0 {
    return "0"
  }
  let raw = x.to_string()
  if raw.length() <= 9 {
    return raw
  }
  let mut mantissa = x.abs()
  let mut exponent = 0
  while mantissa >= 10 {
    mantissa /= 10
    exponent += 1
  }
  while mantissa < 1 {
    mantissa *= 10
    exponent -= 1
  }
  let mut digits = @math.round(mantissa * 1000).to_int()
  if digits == 10000 {
    digits = 1000
    exponent += 1
  }
  if exponent is (-3..<4) {
    return (digits.to_double() /
    @math.pow(10.0, (3 - exponent).to_double()) *
    (if x < 0 { -1.0 } else { 1.0 })).to_string()
  }
  let lead = digits / 1000
  let frac = (digits % 1000).to_string().pad_start(3, '0').trim_end(chars="0")
  let sign = if x < 0 { "-" } else { "" }
  let tail = if frac.is_empty() { "" } else { "." + frac.to_owned() }
  "\{sign}\{lead}\{tail}e\{exponent}"
}

///|
fn coordinates(index : Int32, shape : ReadOnlyArray[Int32]) -> String {
  // A singleton axis may be repeated without increasing the payload.
  // Keep annotations bounded even for unusual ranks.
  if shape.length() > 8 {
    return "flat \{index}"
  }
  let values = Array::make(shape.length(), 0)
  let mut remaining = index
  for i = shape.length() - 1; i >= 0; i = i - 1 {
    values[i] = remaining % shape[i]
    remaining = remaining / shape[i]
  }
  @json.to_json(values).stringify()
}

///|
fn header(
  view : @mtc.ErrorView,
  context : String,
  kind : String,
) -> StringBuilder {
  let result = if view.passed { "PASS" } else { "FAIL" }
  let color = if view.passed { "#146b56" } else { "#b63830" }
  let name = if view.name == view.actual_name {
    view.name
  } else {
    "\{view.name} → \{view.actual_name}"
  }
  let dimensions = if view.shape.length() > 8 {
    "rank \{view.shape.length()}"
  } else {
    @json.to_json(view.shape).stringify()
  }
  let meta = "Shape \{dimensions}      Statistic \{view.statistic}      Element failures \{view.mismatches} / \{view.count}"
  let svg = StringBuilder()
  svg.write_string(
    (
      $|<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="730" viewBox="0 0 1120 730" role="img" aria-labelledby="name detail">
      $|<title id="name">\{xml(name)} · \{kind} · \{result}</title>
      $|<desc id="detail">\{xml(context)}. \{xml(meta)}.</desc>
      #|<style>
      #|text{font-family:"DejaVu Sans",sans-serif;fill:#152c43;font-size:14px}
      #|.muted{fill:#4b6273}.axis{fill:#4b6273;font:12px "DejaVu Sans Mono",monospace}
      #|.value{font:700 22px "DejaVu Sans Mono",monospace}
      #|.label{fill:#466576;font-weight:700;font-size:12px;letter-spacing:1px}
      #|.heading{font-size:18px;font-weight:bold}.cell:hover{stroke:#0f172a;stroke-width:2}
      #|</style>
      #|<rect width="1120" height="730" fill="#f4f7fa"/>
      #|<path d="M40 26h6v18h-6z M49 20h6v24h-6z M58 30h6v14h-6z" fill="#147e76"/>
      $|<text x="76" y="41" class="label">MOONTENSORCHECK  /  \{kind}</text>
      $|<text x="40" y="83" style="font-size:27px;font-weight:bold">\{xml(name,limit=48)}</text>
      $|<text x="40" y="112" class="muted">\{xml(context,limit=88)}</text>
      $|<text x="40" y="141" class="axis" xml:space="preserve">\{xml(meta,limit=120)}</text>
      $|<rect x="972" y="48" width="108" height="43" rx="8" fill="\{color}"/>
      $|<text x="1026" y="76" text-anchor="middle" style="fill:#fff;font-weight:bold;font-size:18px">\{result}</text>
    ),
  )
  svg
}

///|
fn panel(
  out : StringBuilder,
  relative : Bool,
  tolerance : Double,
  note : String,
) -> Unit {
  let top = if relative { 419 } else { 162 }
  let title = if relative { "Relative error" } else { "Absolute error" }
  let unit = if relative { "rtol" } else { "atol" }
  out.write_string(
    (
      $|<g transform="translate(0 \{top})" id="\{unit}">
      #|<rect x="32" width="1056" height="242" rx="12" fill="#fff" stroke="#dce4eb"/>
      $|<text x="56" y="32" class="heading">\{title}</text>
      $|<text x="822" y="31" class="axis" text-anchor="end">\{xml(note)}</text>
      #|<path d="M846 21V220" stroke="#dce4eb"/>
      $|<text x="868" y="32" class="axis">\{unit} = \{number(tolerance)}</text>
    ),
  )
}

///|
fn footer(out : StringBuilder, text : String, tip : String) -> String {
  out.write_string(
    (
      $|<text x="40" y="689" class="muted">\{xml(text)}</text>
      $|<text x="40" y="712" class="axis">\{xml(tip)}</text>
      #|</svg>
    ),
  )
  out.to_string()
}

///|
priv struct Extent {
  mut max : Double
  mut index : Int32
  mut nan : Int32
  mut inf : Int32
}

///|
fn Extent::new() -> Extent {
  { max: 0.0, index: -1, nan: 0, inf: 0, }
}

///|
fn Extent::add(self : Extent, value : Double, index : Int32) -> Unit {
  if value.is_nan() {
    self.nan += 1
  } else if value.is_inf() {
    self.inf += 1
  } else if self.index < 0 || value > self.max {
    self.max = value
    self.index = index
  }
}

///|
fn Extent::label(
  self : Extent,
  out : StringBuilder,
  shape : ReadOnlyArray[Int32],
) -> Unit {
  let value = if self.index >= 0 { number(self.max) } else { "n/a" }
  let location = if self.index >= 0 {
    coordinates(self.index, shape)
  } else {
    "No finite errors"
  }
  out.write_string(
    (
      #|<text x="868" y="66" class="label">FINITE MAXIMUM</text>
      $|<text x="868" y="95" class="value">\{value}<title>\{value} at \{location}</title></text>
      $|<text x="868" y="118" class="axis">\{xml(location,limit=26)}<title>\{location}</title></text>
      $|<text x="868" y="217" class="axis">NaN \{self.nan}   /   Inf \{self.inf}</text>
    ),
  )
}
