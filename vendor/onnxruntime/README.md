# ONNX Runtime headers

The native loader builds against the [ONNX Runtime 1.23.2 session headers](https://github.com/microsoft/onnxruntime/tree/v1.23.2/include/onnxruntime/core/session) under the [MIT license](LICENSE). The two unmodified headers were extracted from Ubuntu `libonnxruntime-dev 1.23.2+dfsg-6ubuntu1`. The Microsoft license text was taken from the ONNX Runtime distribution. The shared runtime and provider binaries are installed separately.

| Header | SHA-256 |
| --- | --- |
| `onnxruntime_c_api.h` | `71125e66180a991d65c9bdbad4aa20daaa1f7a48c7a5c0fa5f18f250ac839a02` |
| `onnxruntime_ep_c_api.h` | `b92778f50c36ecdf53d0344e0129a78b306afed653f81bba8a9597e3e6e9546f` |

Keep the headers together and review the `ORT_API_VERSION` requirement when updating them. Rebuild the CLI and run the [backend tests](../../docs/BACKENDS.md#english).
