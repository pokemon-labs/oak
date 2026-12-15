// Python binding for NN::Rby5::Net (include/nn/rby5/net.h):
// torch-free forward inference for Rby5Net on CPU (Accelerate / Eigen) and
// Apple Silicon GPU (custom Metal compute shaders: fp32, fp16, fp16_fast).

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <stdexcept>
#include <string>

#include <nn/rby5/net.h>

namespace py = pybind11;
using namespace NN::Rby5;

namespace {

template <class T>
using In = py::array_t<T, py::array::c_style | py::array::forcecast>;

int check_inputs(const In<uint8_t> &u8, const In<int16_t> &i16,
                 const In<uint8_t> &legal) {
  if (u8.ndim() != 2 || u8.shape(1) != U8_FIELDS)
    throw std::invalid_argument("u8 must have shape [B, 255]");
  int B = int(u8.shape(0));
  if (i16.ndim() != 2 || i16.shape(0) != B || i16.shape(1) != I16_FIELDS)
    throw std::invalid_argument("i16 must have shape [B, 162]");
  if (legal.ndim() != 2 || legal.shape(0) != B || legal.shape(1) != ACTIONS)
    throw std::invalid_argument("legal must have shape [B, 9]");
  return B;
}

} // namespace

PYBIND11_MODULE(rby5net, m) {
  m.doc() = "Torch-free Rby5Net inference (CPU + custom Metal GPU kernels).";
  m.attr("U8_FIELDS") = U8_FIELDS;
  m.attr("I16_FIELDS") = I16_FIELDS;
  m.attr("ACTIONS") = ACTIONS;
  m.attr("TOKENS") = TOKENS;

  m.def(
      "set_threads",
      [](int n) {
        threads_setting() = std::max(1, n);
#ifndef __APPLE__
        Eigen::setNbThreads(std::max(1, n));
#endif
      },
      py::arg("n"));

  py::class_<Net>(m, "Net")
      .def(py::init<std::string>(), py::arg("path"))
      .def_property_readonly("config",
                             [](const Net &net) {
                               const Config &c = net.config();
                               py::dict d;
                               d["d"] = c.d;
                               d["depth"] = c.depth;
                               d["heads"] = c.heads;
                               d["ff"] = c.ff;
                               d["rms_eps"] = c.rms_eps;
                               return d;
                             })
      .def_property_readonly("gpu", &Net::gpu)
      .def_property_readonly("gpu_mode",
                             [](const Net &net) {
                               return std::string(
                                   gpu_mode_name(net.gpu_mode()));
                             })
      .def_property_readonly("device_name", &Net::device_name)
      .def(
          "set_gpu",
          [](Net &net, py::object mode_obj) -> std::string {
            GpuMode mode = GpuMode::Off;
            if (py::isinstance<py::bool_>(mode_obj)) {
              mode = mode_obj.cast<bool>() ? GpuMode::Fp16Fast : GpuMode::Off;
            } else {
              mode = parse_gpu_mode(mode_obj.cast<std::string>());
            }
            return net.set_gpu(mode);
          },
          py::arg("mode") = "fp16_fast")
      .def(
          "forward_policy_value",
          [](Net &net, const In<uint8_t> &u8, const In<int16_t> &i16,
             const In<uint8_t> &legal) {
            int B = check_inputs(u8, i16, legal);
            py::array_t<float> logits({B, ACTIONS});
            py::array_t<float> vlogits({B, 3});
            {
              py::gil_scoped_release release;
              net.forward_policy_value(B, u8.data(), i16.data(), legal.data(),
                                       logits.mutable_data(),
                                       vlogits.mutable_data());
            }
            return py::make_tuple(logits, vlogits);
          },
          py::arg("u8"), py::arg("i16"), py::arg("legal"))
      .def(
          "forward_value_only",
          [](Net &net, const In<uint8_t> &u8, const In<int16_t> &i16,
             const In<uint8_t> &legal) {
            int B = check_inputs(u8, i16, legal);
            py::array_t<float> vals({B});
            {
              py::gil_scoped_release release;
              net.forward_value_only(B, u8.data(), i16.data(), legal.data(),
                                     vals.mutable_data());
            }
            return vals;
          },
          py::arg("u8"), py::arg("i16"), py::arg("legal"))
      .def(
          "sample_actions",
          [](Net &net, const In<uint8_t> &u8, const In<int16_t> &i16,
             const In<uint8_t> &legal, uint64_t seed, float clip, float temp) {
            int B = check_inputs(u8, i16, legal);
            py::array_t<uint8_t> picks({B});
            {
              py::gil_scoped_release release;
              net.sample_actions(B, u8.data(), i16.data(), legal.data(), seed,
                                 picks.mutable_data(), clip, temp);
            }
            return picks;
          },
          py::arg("u8"), py::arg("i16"), py::arg("legal"), py::arg("seed") = 0,
          py::arg("clip") = 0.0f, py::arg("temp") = 1.0f)
      .def("reset_timing", &Net::reset_timing)
      .def_property_readonly("timing", [](const Net &net) {
        const Timing &t = net.timing();
        py::dict d;
        d["policy_calls"] = t.policy_calls;
        d["policy_rows"] = t.policy_rows;
        d["value_calls"] = t.value_calls;
        d["value_rows"] = t.value_rows;
        d["sample_calls"] = t.sample_calls;
        d["sample_rows"] = t.sample_rows;
        d["policy_s"] = t.policy_s;
        d["value_s"] = t.value_s;
        d["sample_s"] = t.sample_s;
        d["gpu_s"] = t.gpu_s;
        return d;
      });
}
