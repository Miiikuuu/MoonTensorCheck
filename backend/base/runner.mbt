// SPDX-FileCopyrightText: Copyright (c) 1993-2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Adapted from Polygraphy backend/base/loader.py and runner.py.
// A loader opens one backend session per activation. The base runner
// checks inputs, manages ownership and records inference time in seconds.

///|
/// Active backend state. Supply immutable metadata, a synchronous inference
/// function and a non-throwing cleanup function that releases all resources.
pub(all) struct Session {
  inputs : @mtc.TensorMetadata
  infer : (@mtc.Tensors) -> @mtc.IterationResult raise @mtc.InputError
  close : () -> Unit
}

///|
priv enum State {
  Inactive
  Loading
  Active(Session)
  Inferring
  Closing
}

///|
/// A reusable backend runner. A loader owns tentative resources until it
/// returns a Session. From that point the runner owns the session.
struct Runner {
  name : String
  load : () -> Session raise @mtc.InputError
  mut state : State
  mut runtime : Double?
}

///|
/// Construct a runner without opening the model or initializing a runtime.
pub fn Runner::new(
  name : String,
  load : () -> Session raise @mtc.InputError,
) -> Runner raise @mtc.InputError {
  guard !name.is_blank() else { raise @mtc.InvalidInput("blank runner name") }
  { name, load, state: Inactive, runtime: None, }
}

///|
/// Name stored in result documents.
pub fn Runner::name(self : Runner) -> String {
  self.name
}

///|
/// Whether the backend is loaded and ready for inference.
pub fn Runner::is_active(self : Runner) -> Bool {
  self.state is Active(_)
}

///|
/// Load a session once. An activation failure leaves the runner reusable.
pub fn Runner::activate(self : Runner) -> Unit raise @mtc.InputError {
  match self.state {
    Active(_) => return
    Inactive => ()
    Loading | Inferring | Closing =>
      raise @mtc.InvalidInput("\{self.name}: runner is busy")
  }
  self.state = Loading
  let session = (self.load)() catch {
    @mtc.InvalidInput(msg) => {
      self.state = Inactive
      raise @mtc.InvalidInput("\{self.name}: activation failed: \{msg}")
    }
  }
  self.state = Active(session)
}

///|
fn Runner::active_session(self : Runner) -> Session raise @mtc.InputError {
  guard self.state is Active(session) else {
    raise @mtc.InvalidInput("\{self.name}: expected an active, idle runner")
  }
  session
}

///|
/// Read the input contract of the currently loaded model.
pub fn Runner::input_metadata(
  self : Runner,
) -> @mtc.TensorMetadata raise @mtc.InputError {
  self.active_session().inputs
}

///|
/// Infer one sample. A backend may supply its own elapsed time in seconds.
/// Otherwise measure the inference callback, excluding input validation.
pub fn Runner::infer(
  self : Runner,
  inputs : @mtc.Tensors,
) -> @mtc.IterationResult raise @mtc.InputError {
  let session = self.active_session()
  self.runtime = None
  @mtc.check_inputs(session.inputs, inputs) catch {
    @mtc.InvalidInput(msg) => raise @mtc.InvalidInput("\{self.name}: \{msg}")
  }
  self.state = Inferring
  defer {
    self.state = Active(session)
  }
  let start = @bench.monotonic_clock_start()
  let result = (session.infer)(inputs) catch {
    @mtc.InvalidInput(msg) =>
      raise @mtc.InvalidInput("\{self.name}: inference failed: \{msg}")
  }
  let seconds = match result.runtime {
    Some(x) => x
    None => @bench.monotonic_clock_end(start) / 1000000.0
  }
  guard seconds.is_finite() && seconds >= 0 else {
    raise @mtc.InvalidInput("\{self.name}: invalid inference time")
  }
  self.runtime = Some(seconds)
  { ..result, runtime: Some(seconds), }
}

///|
/// Last successful inference time in this session. A failed inference
/// invalidates the previous measurement.
pub fn Runner::last_inference_time(self : Runner) -> Double? {
  self.runtime
}

///|
/// Close a loaded session exactly once. A callback cannot release the
/// session while its own invocation is still using it.
pub fn Runner::deactivate(self : Runner) -> Unit {
  if self.state is Active(session) {
    self.state = Closing
    self.runtime = None
    (session.close)()
    self.state = Inactive
  }
}

///|
/// Borrow an active runner or own its activation for the callback's lifetime.
pub fn[T] Runner::with_session(
  self : Runner,
  body : (Runner) -> T raise @mtc.InputError,
) -> T raise @mtc.InputError {
  let owned = !self.is_active()
  self.activate()
  defer (if owned { self.deactivate() })
  body(self)
}
