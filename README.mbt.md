# MoonTensorCheck

Compare named tensors in MoonBit. Find the first mismatched output, count errors and inspect failing coordinates. The root package has no external dependencies. For the native CLI, file formats and model runners, see the [full guide](https://github.com/Miiikuuu/MoonTensorCheck#english).

## Catch a regression

In an existing MoonBit project, run `moon add Miiikuuu/moon_tensor_check`. Import the comparator in `moon.pkg` for the test below. Omit `for "test"` when using it in production code.

```text
import {
  "Miiikuuu/moon_tensor_check",
} for "test"
```

Save the following test as `scores_test.mbt` in that package and run `moon test`. Only the second score changes, from 1 to 1.5. Both its absolute and relative errors are 0.5. With each tolerance set to 0.25, the comparator should flag index `[1]`.

```mbt check
///|
test "locate a score regression" {
  let reference : @moon_tensor_check.Tensor = {
    name: "scores",
    shape: [2],
    dtype: "float32",
    data: [0.0, 1.0],
  }
  let actual = { ..reference, data: [0.0, 1.5], }
  let baseline = @moon_tensor_check.from_tensors([reference])
  let report = @moon_tensor_check.compare(
    baseline,
    @moon_tensor_check.from_tensors([actual]),
    atol=0.25,
    rtol=0.25,
  )
  assert_false(report.passed)
  assert_true(report.first_failure == Some("scores"))
  let stats = report.checks[0].stats.unwrap()
  assert_true(stats.mismatches == 1)
  assert_true(stats.samples[0].index == [1])
  assert_true(stats.samples[0].abs_diff == 0.5)
}
```

Pass the reference first. In the default elementwise mode, a finite value passes if `abs_diff <= atol` **or** `rel_diff <= rtol`. The two limits are checked separately. In this example, raising either limit to 0.5 makes the second score pass. The [three CLI examples](https://github.com/Miiikuuu/MoonTensorCheck/blob/main/docs/REVIEW.md#english) also cover shape errors, missing outputs and unexpected outputs.

For the command line on Linux, install `moonc v1.0.0-rc3` or newer and a C compiler. Run `moon install Miiikuuu/moon_tensor_check/cmd/moontensorcheck` and check `moontensorcheck --help`.

## 简体中文

MoonTensorCheck 按名称比较张量，找出首个异常输出，统计误差并定位超差坐标。根包没有外部依赖。在现有 MoonBit 项目中执行 `moon add Miiikuuu/moon_tensor_check`，把上面的导入声明加到 `moon.pkg`，把测试保存为同一包中的 `scores_test.mbt`，然后运行 `moon test`。在业务代码中调用时，去掉导入声明末尾的 `for "test"`。

第一个参数是参考值。默认逐元素比较时，有限数值只要满足 `abs_diff <= atol` **或** `rel_diff <= rtol` 就通过，两项容差分别判断。示例将第二个分数从 1 改为 1.5，绝对误差和相对误差都是 0.5。两项容差都设为 0.25 时，比较器会报告 `scores[1]` 超差。将任一容差提高到 0.5 即可通过。另见[三个可复现场景](https://github.com/Miiikuuu/MoonTensorCheck/blob/main/docs/REVIEW.md#简体中文)和[完整指南](https://github.com/Miiikuuu/MoonTensorCheck#简体中文)。

在 Linux 上使用命令行工具时，请先安装 `moonc v1.0.0-rc3` 或更新版本以及 C 编译器。运行 `moon install Miiikuuu/moon_tensor_check/cmd/moontensorcheck`，再用 `moontensorcheck --help` 查看参数。

## License

[Third-party notices](https://github.com/Miiikuuu/MoonTensorCheck/blob/main/NOTICE)

[Apache-2.0](https://github.com/Miiikuuu/MoonTensorCheck/blob/main/LICENSE). The comparator adapts [NVIDIA Polygraphy](https://github.com/NVIDIA/TensorRT/tree/98adec82349b3ae22aa3f753d733b9a1a84d497d/tools/Polygraphy). The optional ONNX Runtime adapter includes [MIT-licensed headers](https://github.com/Miiikuuu/MoonTensorCheck/tree/main/vendor/onnxruntime).
