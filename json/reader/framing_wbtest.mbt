// SPDX-License-Identifier: Apache-2.0

///|
test "every input split preserves original iteration offsets and UTF-8" {
  let first =
    #|{"outputs":{"array":"中[\\\"\\}]\"{层"},"extra":[{},[{}]]}
  let second =
    #|{"runner":"\u4e2d","outputs":{"items":[1, -0, "NaN"]}}
  for
    (polygraphy, text) in [
      (
        false,
        "{\"runners\":[{\"name\":\"中\",\"iterations\":[\{first},\{second}]}]}",
      ),
      (
        true,
        "{\"lst\":[[\"中\",[\{first},\{second}]]],\"polygraphy_class\":\"RunResults\"}",
      ),
    ] {
    let bytes = @utf8.encode(text)
    for middle in 0..<=bytes.length() {
      let f = Framer::new()
      f.feed(bytes[:middle])
      f.feed(bytes[middle:])
      let layout = f.finish().unwrap()
      assert_true(layout.count == 2 && layout.names == ["中"])
      assert_true(layout.polygraphy == polygraphy)
      for i, expected in [first, second] {
        let span = layout.spans[i]
        let offset = span.offset.to_int()
        assert_eq(@utf8.decode(bytes[offset:offset + span.size]), expected)
      }
    }
  }
}

///|
test "ambiguous extension objects fall back without shifting rows" {
  let f = Framer::new()
  f.feed(
    b"{\"runners\":[{\"extras\":[{}],\"name\":\"a\",\"iterations\":[{}]}]}",
  )
  assert_true(f.finish() is None)
}

///|
test "bad run envelopes cannot supply a valid index" {
  for
    text in [
      "{\"runners\":[", "{\"runners\":[}", "{\"runners\":[],\"runners\":[]}", "{\"runners\":[{\"name\":\"\",\"iterations\":[{}]}]}",
      "{\"runners\":[{\"name\":\"a\",\"iterations\":[null]}]}", "{\"runners\":[{\"name\":\"a\",\"iterations\":[]}]}",
      "{\"runners\":[{\"name\":\"a\",\"iterations\":[{}]},{\"name\":\"b\",\"iterations\":[]}]}",
      "{\"lst\":[[0,[{}]]],\"polygraphy_class\":\"RunResults\"}",
    ] {
    ignore(
      @test.expect_error(() => {
        let f = Framer::new()
        f.feed(@utf8.encode(text))
        f.finish()
      }),
    )
  }
}

///|
async test "read out of order, detect changed files and keep decoded arrays" {
  let folder = @fs.tmpdir(prefix="mtc-index")
  defer @fs.remove(folder, recursive=true)
  let path = folder + "/matrix.json"
  let text =
    #|{"runners":[{"name":"a","iterations":[
    #|{"outputs":{"tensors":[{"name":"x","shape":[],"dtype":"float64","data":[1]}]}},
    #|{"runtime":0.25,"outputs":{"tensors":[{"name":"x","shape":[],"dtype":"float64","data":[2]}]}}
    #|]}]}
  @fs.write_text(path, text, create_mode=CreateNew)
  let small = open_index(path, min_bytes=1024L)
  assert_true(small is None)
  let reader = open_index(path).unwrap()
  defer reader.close()
  assert_eq(reader.iteration_count(), 2)
  let together = reader.read(0, max_iterations=100)
  assert_eq(together.iteration_count(), 2)
  assert_true(together.runners[0].iterations[1].runtime == Some(0.25))
  let last = reader.read(1)
  assert_true(last.runners[0].iterations[0].runtime == Some(0.25))
  let first = reader.read(0)
  assert_true(
    first.runners[0].iterations[0].outputs.get("x").unwrap().data == [1.0],
  )
  for index in [-1, 2] {
    let failed = try {
      ignore(reader.read(index))
      false
    } catch {
      _ => true
    }
    assert_true(failed)
  }
  @fs.write_text(path, text + " ")
  let changed = try {
    ignore(reader.read(0))
    false
  } catch {
    _ => true
  }
  assert_true(changed)
  reader.close()
  let closed = try {
    ignore(reader.read(0))
    false
  } catch {
    _ => true
  }
  assert_true(closed)
  assert_true(
    last.runners[0].iterations[0].outputs.get("x").unwrap().data == [2.0],
  )
}
