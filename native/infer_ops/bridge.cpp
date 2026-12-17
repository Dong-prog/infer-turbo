// SPDX-License-Identifier: Apache-2.0
// The infer-ops vendor is loaded by absolute path. Never resolve custom symbols
// through RTLD_DEFAULT (other CANN vendors can export the same names).
#include <dlfcn.h>
#include <memory>
#include <string>
#include <vector>

#include <torch/extension.h>
#include "aclnn/acl_meta.h"
#include "torch_npu/csrc/core/npu/NPUFormat.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace {
using Tensor = at::Tensor;
using Descriptors = std::vector<std::shared_ptr<aclTensor>>;
using Execute = int (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);

aclDataType dtype(const Tensor& t) {
    switch (t.scalar_type()) {
        case at::kBFloat16: return ACL_BF16;
        case at::kFloat: return ACL_FLOAT;
        case at::kHalf: return ACL_FLOAT16;
        case at::kInt: return ACL_INT32;
        default: TORCH_CHECK(false, "Unsupported ACLNN tensor type");
    }
}

class Vendor {
    void* handle;
public:
    explicit Vendor(const std::string& path) : handle(dlopen(path.c_str(), RTLD_LOCAL | RTLD_NOW)) {
        TORCH_CHECK(handle, "Cannot load infer-ops: ", dlerror());
    }
    // Keep the library mapped until process exit for queued work and ACL graphs.
    void run(const std::string& name, const std::vector<Tensor>& tensors,
             double /*value*/, int64_t count, int64_t /*second*/) {
        // Keep Vendor.run's positional API, but only resolve the two GDN kernels.
        const bool decode = name == "MegaGdnDecode";
        TORCH_CHECK((decode && tensors.size() == 14) || (name == "MegaChunkGdn" && tensors.size() == 22),
                    "Unsupported infer-ops GDN signature: ", name);
        TORCH_CHECK(tensors[0].device().type() == c10::DeviceType::PrivateUse1);
        const auto device = tensors[0].device();
        c10::DeviceGuard guard(device);
        auto refs = std::make_shared<Descriptors>();
        std::vector<const aclTensor*> t;
        for (const auto& x : tensors) {
            TORCH_CHECK(x.device() == device && x.is_contiguous() && x.numel() > 0);
            auto format = at_npu::native::get_npu_format(x);
            TORCH_CHECK(format == ACL_FORMAT_ND || format == ACL_FORMAT_NCHW, "Expected ND tensor");
            auto* desc = aclCreateTensor(x.sizes().data(), x.dim(), dtype(x), x.strides().data(), 0,
                                         ACL_FORMAT_ND, x.sizes().data(), x.dim(), x.data_ptr());
            TORCH_CHECK(desc, "aclCreateTensor failed");
            refs->emplace_back(desc, aclDestroyTensor);
            t.push_back(desc);
        }
        const std::string op = decode ? "aclnnMegaGdnDecode" : "aclnnMegaChunkGdn";
        auto execute = reinterpret_cast<Execute>(dlsym(handle, op.c_str()));
        auto* query = dlsym(handle, (op + "GetWorkspaceSize").c_str());
        TORCH_CHECK(execute && query, "Missing ", op);
        uint64_t bytes = 0;
        aclOpExecutor* executor = nullptr;
        auto prepare = [&](auto... args) {
            using Query = int (*)(decltype(args)..., uint64_t*, aclOpExecutor**);
            auto status = reinterpret_cast<Query>(query)(args..., &bytes, &executor);
            TORCH_CHECK(status == 0, op, " query failed: ", status);
        };
        if (decode) {
            // The convolution and SSM state outputs alias their input banks.
            prepare(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9], t[10], t[11],
                    true, t[12], t[5], t[8], t[13]);
        } else {
            auto out = [&](size_t i) { return const_cast<aclTensor*>(t.at(i)); };
            prepare(t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9], count, true,
                    out(10), out(11), out(12), out(13), out(14), out(15), out(16), out(17), out(18),
                    out(19), out(20), out(21));
        }
        auto workspace = at::empty({static_cast<int64_t>(bytes)}, tensors[0].options().dtype(at::kByte));
        auto* ptr = bytes ? workspace.data_ptr() : nullptr;
        auto stream = c10_npu::getCurrentNPUStream().stream(false);
        at_npu::native::OpCommand cmd;
        cmd.Name(op);
        // Capture descriptors, never at::Tensor (which would pin storage in the task queue).
        cmd.SetCustomHandler([=]() -> int {
            int rc = execute(ptr, bytes, executor, stream);
            refs->clear();
            TORCH_CHECK(rc == 0, op, " failed: ", rc);
            return rc;
        });
        cmd.Run();
    }
};
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    pybind11::class_<Vendor>(m, "Vendor")
        .def(pybind11::init<const std::string&>())
        .def("run", &Vendor::run);
}
