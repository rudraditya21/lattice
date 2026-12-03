#include "runtime/tensor_gpu.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "runtime/backend.h"
#include "runtime/backends/backend_error.h"
#include "runtime/backends/backend_log.h"
#include "runtime/backends/cuda_abi.h"
#include "runtime/backends/cuda_backend.h"
#include "runtime/backends/device_caps.h"
#include "runtime/backends/hip_abi.h"
#include "runtime/backends/hip_backend.h"
#include "runtime/backends/kernel_registry.h"
#include "runtime/backends/opencl_abi.h"
#include "runtime/backends/opencl_backend.h"
#include "runtime/ops.h"
#include "runtime/tensor_utils.h"
#include "util/error.h"

#if defined(__APPLE__)
#include "runtime/backends/metal_abi.h"
#include "runtime/backends/metal_backend.h"
#endif

namespace lattice::runtime {

namespace {

constexpr size_t kMaxTensorDims = cuda::kMaxTensorDims;

using ElemwiseParams = cuda::ElemwiseParams;
using ReduceParams = cuda::ReduceParams;
using TransposeParams = cuda::TransposeParams;
using Conv2dParams = cuda::Conv2dParams;
using Pool2dParams = cuda::Pool2dParams;
using FftParams = cuda::FftParams;
using SolveParams = cuda::SolveParams;
using LuParams = cuda::LuParams;
using QrParams = cuda::QrParams;
using SvdParams = cuda::SvdParams;
using QuantileParams = cuda::QuantileParams;
using CorrelationParams = cuda::CorrelationParams;
using RegressionParams = cuda::RegressionParams;

KernelVendor VendorFromId(uint64_t vendor_id) {
    switch (vendor_id) {
        case 0x10DE:
            return KernelVendor::kNvidia;
        case 0x1002:
            return KernelVendor::kAmd;
        case 0x8086:
            return KernelVendor::kIntel;
        case 0x106B:
            return KernelVendor::kApple;
        default:
            return KernelVendor::kAny;
    }
}

KernelVendor VendorFromString(std::string_view name) {
    std::string upper(name);
    std::transform(
        upper.begin(), upper.end(), upper.begin(),
        [](unsigned char c) { return static_cast<char>(std::toupper(c)); });
    if (upper.find("NVIDIA") != std::string::npos) {
        return KernelVendor::kNvidia;
    }
    if (upper.find("AMD") != std::string::npos ||
        upper.find("ADVANCED MICRO DEVICES") != std::string::npos) {
        return KernelVendor::kAmd;
    }
    if (upper.find("INTEL") != std::string::npos) {
        return KernelVendor::kIntel;
    }
    if (upper.find("APPLE") != std::string::npos) {
        return KernelVendor::kApple;
    }
    return KernelVendor::kAny;
}

struct KernelSpec {
    std::string_view name;
};

KernelSpec DispatchKernel(KernelOp op, const KernelDispatchKey& key) {
    const KernelDefinition* def = SelectKernelDefinition(op, key);
    if (!def)
        return {};
    return {def->name};
}

KernelSpec ElemwiseKernel(const KernelDispatchKey& key, parser::BinaryOp op) {
    switch (op) {
        case parser::BinaryOp::kAdd:
            return DispatchKernel(KernelOp::kElemwiseAdd, key);
        case parser::BinaryOp::kSub:
            return DispatchKernel(KernelOp::kElemwiseSub, key);
        case parser::BinaryOp::kMul:
            return DispatchKernel(KernelOp::kElemwiseMul, key);
        case parser::BinaryOp::kDiv:
            return DispatchKernel(KernelOp::kElemwiseDiv, key);
        default:
            return {};
    }
}

KernelSpec ReduceKernel(const KernelDispatchKey& key, ReduceKind kind) {
    switch (kind) {
        case ReduceKind::kSum:
            return DispatchKernel(KernelOp::kReduceSum, key);
        case ReduceKind::kMean:
            return DispatchKernel(KernelOp::kReduceMean, key);
        case ReduceKind::kVar:
            return DispatchKernel(KernelOp::kReduceVar, key);
        case ReduceKind::kStd:
            return DispatchKernel(KernelOp::kReduceStd, key);
    }
    return {};
}

struct LaunchConfig {
    uint32_t dims = 1;
    uint32_t grid[3] = {1, 1, 1};
    uint32_t block[3] = {1, 1, 1};
    bool use_local = false;
};

size_t MaxWorkGroupSize(const DeviceCapabilities& caps) {
    if (caps.max_work_group_size != 0) {
        return caps.max_work_group_size;
    }
    if (caps.max_threads_per_block != 0) {
        return caps.max_threads_per_block;
    }
    return 256;
}

size_t MaxWorkItemSize(const DeviceCapabilities& caps, size_t dim) {
    if (dim >= 3)
        return 0;
    return caps.max_work_item_sizes[dim];
}

size_t LocalMemLimit(const DeviceCapabilities& caps) {
    if (caps.shared_mem_bytes != 0) {
        return caps.shared_mem_bytes;
    }
    return caps.local_mem_bytes;
}

uint32_t ClampBlockSize(uint32_t requested, const DeviceCapabilities& caps) {
    size_t max_block = MaxWorkGroupSize(caps);
    if (max_block == 0)
        return requested;
    return static_cast<uint32_t>(
        std::max<size_t>(1, std::min<size_t>(requested, max_block)));
}

bool TileFits(const DeviceCapabilities& caps,
              uint32_t tile,
              size_t local_bytes) {
    size_t max_group = MaxWorkGroupSize(caps);
    if (max_group != 0 && static_cast<size_t>(tile) * tile > max_group) {
        return false;
    }
    size_t max_x = MaxWorkItemSize(caps, 0);
    size_t max_y = MaxWorkItemSize(caps, 1);
    if (max_x != 0 && tile > max_x)
        return false;
    if (max_y != 0 && tile > max_y)
        return false;
    size_t local_limit = LocalMemLimit(caps);
    if (local_limit != 0 && local_bytes > local_limit) {
        return false;
    }
    return true;
}

LaunchConfig Make1DLaunch(uint64_t count) {
    LaunchConfig cfg;
    cfg.dims = 1;
    cfg.block[0] = 256;
    cfg.grid[0] =
        static_cast<uint32_t>((count + cfg.block[0] - 1) / cfg.block[0]);
    cfg.use_local = true;
    return cfg;
}

LaunchConfig Make1DLaunch(uint64_t count, const DeviceCapabilities& caps) {
    LaunchConfig cfg;
    cfg.dims = 1;
    cfg.block[0] = ClampBlockSize(256, caps);
    cfg.grid[0] =
        static_cast<uint32_t>((count + cfg.block[0] - 1) / cfg.block[0]);
    cfg.use_local = true;
    return cfg;
}

LaunchConfig Make2DLaunch(uint64_t width, uint64_t height) {
    LaunchConfig cfg;
    cfg.dims = 2;
    cfg.block[0] = 16;
    cfg.block[1] = 16;
    cfg.grid[0] =
        static_cast<uint32_t>((width + cfg.block[0] - 1) / cfg.block[0]);
    cfg.grid[1] =
        static_cast<uint32_t>((height + cfg.block[1] - 1) / cfg.block[1]);
    cfg.use_local = true;
    return cfg;
}

LaunchConfig MakeTiled2DLaunch(uint64_t width, uint64_t height, uint32_t tile) {
    LaunchConfig cfg;
    cfg.dims = 2;
    cfg.block[0] = tile;
    cfg.block[1] = tile;
    cfg.grid[0] = static_cast<uint32_t>((width + tile - 1) / tile);
    cfg.grid[1] = static_cast<uint32_t>((height + tile - 1) / tile);
    cfg.use_local = true;
    return cfg;
}

LaunchConfig MakeTiled2DLaunch(uint64_t width,
                               uint64_t height,
                               uint32_t tile,
                               const DeviceCapabilities& caps) {
    (void)caps;
    return MakeTiled2DLaunch(width, height, tile);
}

LaunchConfig MakeSingleLaunch() {
    LaunchConfig cfg;
    cfg.dims = 1;
    cfg.block[0] = 1;
    cfg.grid[0] = 1;
    cfg.use_local = false;
    return cfg;
}

LaunchConfig MakeReduceLaunch() {
    LaunchConfig cfg;
    cfg.dims = 1;
    cfg.block[0] = 256;
    cfg.grid[0] = 1;
    cfg.use_local = true;
    return cfg;
}

LaunchConfig MakeReduceLaunch(const DeviceCapabilities& caps) {
    LaunchConfig cfg;
    cfg.dims = 1;
    cfg.block[0] = ClampBlockSize(256, caps);
    cfg.grid[0] = 1;
    cfg.use_local = true;
    return cfg;
}

LaunchConfig MakeVectorLaunch(uint64_t count, uint32_t vec_width) {
    uint64_t vec_count = (count + vec_width - 1) / vec_width;
    return Make1DLaunch(vec_count);
}

LaunchConfig MakeVectorLaunch(uint64_t count,
                              uint32_t vec_width,
                              const DeviceCapabilities& caps) {
    uint64_t vec_count = (count + vec_width - 1) / vec_width;
    return Make1DLaunch(vec_count, caps);
}

struct GpuBuffer {
    BackendType backend = BackendType::kCPU;
    int device_index = 0;
    size_t bytes = 0;
    OpenCLBuffer opencl;
    CudaBuffer cuda;
    HipBuffer hip;
#if defined(__APPLE__)
    MetalBuffer metal;
#endif
};

struct GpuKernel {
    BackendType backend = BackendType::kCPU;
    int device_index = 0;
    std::string name;
    OpenCLKernel opencl;
    CudaKernel cuda;
    HipKernel hip;
#if defined(__APPLE__)
    MetalKernel metal;
#endif
};

struct GpuArg {
    enum class Kind { kBuffer, kValue };
    Kind kind = Kind::kValue;
    const GpuBuffer* buffer = nullptr;
    std::vector<uint8_t> value;

    static GpuArg Buffer(const GpuBuffer& buffer) {
        GpuArg arg;
        arg.kind = Kind::kBuffer;
        arg.buffer = &buffer;
        return arg;
    }

    static GpuArg Value(const void* data, size_t size) {
        GpuArg arg;
        arg.kind = Kind::kValue;
        arg.value.assign(static_cast<const uint8_t*>(data),
                         static_cast<const uint8_t*>(data) + size);
        return arg;
    }
};

struct BufferCleanup {
    explicit BufferCleanup(class GpuExecutor& exec) : exec_(exec) {}
    ~BufferCleanup();
    void Add(GpuBuffer* buf) { buffers_.push_back(buf); }

   private:
    class GpuExecutor& exec_;
    std::vector<GpuBuffer*> buffers_;
};

class GpuExecutor {
   public:
    static GpuExecutor& Instance() {
        static GpuExecutor exec;
        return exec;
    }

    Status EnsureInitialized() {
        std::lock_guard<std::mutex> lock(mu_);
        if (initialized_)
            return init_status_;
        initialized_ = true;

        const Backend* backend = GetDefaultBackend();
        if (!backend || backend->Type() == BackendType::kCPU) {
            init_status_ = Status::Unavailable("GPU backend not selected");
            return init_status_;
        }

        exec_config_ = backend->GetExecutionConfig();

        auto stream_or = backend->CreateStream();
        if (!stream_or.ok()) {
            init_status_ = stream_or.status();
            return init_status_;
        }

        backend_type_ = backend->Type();
        switch (backend_type_) {
            case BackendType::kOpenCL:
                opencl_ = static_cast<const OpenCLBackend*>(backend);
                device_count_ = opencl_->DeviceCount();
                break;
            case BackendType::kCUDA:
                cuda_ = static_cast<const CudaBackend*>(backend);
                device_count_ = cuda_->DeviceCount();
                break;
            case BackendType::kHIP:
                hip_ = static_cast<const HipBackend*>(backend);
                device_count_ = hip_->DeviceCount();
                break;
            case BackendType::kMetal:
#if defined(__APPLE__)
                metal_ = static_cast<const MetalBackend*>(backend);
                device_count_ = metal_->DeviceCount();
                break;
#else
                init_status_ = Status::Unavailable(
                    "Metal backend unavailable on this platform");
                return init_status_;
#endif
            case BackendType::kCPU:
                init_status_ = Status::Unavailable("GPU backend not selected");
                return init_status_;
        }

        switch (backend_type_) {
            case BackendType::kOpenCL:
                if (!opencl::IsAbiCompatible(opencl::kAbiVersion)) {
                    init_status_ = Status::Invalid("OpenCL ABI incompatible");
                    return init_status_;
                }
                break;
            case BackendType::kCUDA:
                if (!cuda::IsAbiCompatible(cuda::kAbiVersion)) {
                    init_status_ = Status::Invalid("CUDA ABI incompatible");
                    return init_status_;
                }
                break;
            case BackendType::kHIP:
                if (!hip::IsAbiCompatible(hip::kAbiVersion)) {
                    init_status_ = Status::Invalid("HIP ABI incompatible");
                    return init_status_;
                }
                break;
            case BackendType::kMetal:
#if defined(__APPLE__)
                if (!metal::IsAbiCompatible(metal::kAbiVersion)) {
                    init_status_ = Status::Invalid("Metal ABI incompatible");
                    return init_status_;
                }
#endif
                break;
            case BackendType::kCPU:
                break;
        }

        if (device_count_ <= 0) {
            init_status_ = Status::Unavailable("No GPU devices available");
            return init_status_;
        }

        device_index_ = 0;
        use_fp64_ = false;
        device_caps_ = {};
        dispatch_key_ = {};
        std::vector<DeviceCapabilities> caps;
        switch (backend_type_) {
            case BackendType::kOpenCL:
                caps = opencl_->DeviceCaps();
                break;
            case BackendType::kCUDA:
                caps = cuda_->DeviceCaps();
                break;
            case BackendType::kHIP:
                caps = hip_->DeviceCaps();
                break;
            case BackendType::kMetal:
#if defined(__APPLE__)
                caps = metal_->DeviceCaps();
#endif
                break;
            case BackendType::kCPU:
                break;
        }
        if (!caps.empty() && device_index_ < static_cast<int>(caps.size())) {
            device_caps_ = caps[static_cast<size_t>(device_index_)];
        }
        if (device_caps_.quirks.disabled) {
            std::string reason = device_caps_.quirks.reason;
            if (reason.empty()) {
                reason = "device disabled by quirks";
            }
            init_status_ = Status::Unavailable(reason);
            return init_status_;
        }
        if (device_caps_.fp64 == CapabilityStatus::kYes) {
            use_fp64_ = true;
        }
        if (device_caps_.quirks.flags & kDisableFp64) {
            use_fp64_ = false;
        }

        dispatch_key_.backend = backend_type_;
        dispatch_key_.use_fp64 = use_fp64_;
        dispatch_key_.vectorize = VectorizeEnabled();
        switch (backend_type_) {
            case BackendType::kCUDA: {
                auto info = cuda_->DeviceInfo();
                if (!info.empty()) {
                    const auto& desc = info[device_index_];
                    dispatch_key_.vendor = KernelVendor::kNvidia;
                    dispatch_key_.arch_major =
                        static_cast<uint32_t>(desc.major);
                    dispatch_key_.arch_minor =
                        static_cast<uint32_t>(desc.minor);
                }
                break;
            }
            case BackendType::kHIP: {
                dispatch_key_.vendor = KernelVendor::kAmd;
                break;
            }
            case BackendType::kMetal: {
#if defined(__APPLE__)
                dispatch_key_.vendor = KernelVendor::kApple;
#endif
                break;
            }
            case BackendType::kOpenCL: {
                auto info = opencl_->DeviceInfo();
                if (!info.empty()) {
                    const auto& desc = info[device_index_];
                    dispatch_key_.vendor = VendorFromId(desc.vendor_id);
                    if (dispatch_key_.vendor == KernelVendor::kAny) {
                        dispatch_key_.vendor = VendorFromString(desc.vendor);
                    }
                }
                break;
            }
            case BackendType::kCPU:
                break;
        }

        kernel_dir_ = FindKernelDir(backend_type_);
        if (kernel_dir_.empty()) {
            init_status_ = Status::Unavailable("Kernel directory not found");
            return init_status_;
        }

        init_status_ = Status::OK();
        return init_status_;
    }

    bool Enabled() { return EnsureInitialized().ok(); }

    BackendType Type() const { return backend_type_; }
    int DeviceIndex() const { return device_index_; }
    bool UseFp64() const { return use_fp64_; }
    const KernelDispatchKey& DispatchKey() const { return dispatch_key_; }
    const ExecutionConfig& ExecConfig() const { return exec_config_; }
    const DeviceCapabilities& DeviceCaps() const { return device_caps_; }
    bool VectorizeEnabled() const {
        return exec_config_.enable_vectorize &&
               (device_caps_.quirks.flags & kDisableVectorize) == 0;
    }
    bool PreferSmallTiles() const {
        return (device_caps_.quirks.flags & kPreferSmallTiles) != 0;
    }
    bool Prefer1DLaunch() const {
        return (device_caps_.quirks.flags & kPrefer1DLaunch) != 0;
    }

    StatusOr<GpuBuffer> AllocateBuffer(size_t bytes) {
        Status status = EnsureInitialized();
        if (!status.ok())
            return status;
        switch (backend_type_) {
            case BackendType::kOpenCL: {
                auto buf_or = opencl_->CreateBuffer(device_index_, bytes);
                if (!buf_or.ok())
                    return buf_or.status();
                GpuBuffer out;
                out.backend = backend_type_;
                out.device_index = device_index_;
                out.bytes = buf_or.value().bytes;
                out.opencl = buf_or.value();
                return out;
            }
            case BackendType::kCUDA: {
                auto buf_or = cuda_->CreateBuffer(device_index_, bytes);
                if (!buf_or.ok())
                    return buf_or.status();
                GpuBuffer out;
                out.backend = backend_type_;
                out.device_index = device_index_;
                out.bytes = buf_or.value().bytes;
                out.cuda = buf_or.value();
                return out;
            }
            case BackendType::kHIP: {
                auto buf_or = hip_->CreateBuffer(device_index_, bytes);
                if (!buf_or.ok())
                    return buf_or.status();
                GpuBuffer out;
                out.backend = backend_type_;
                out.device_index = device_index_;
                out.bytes = buf_or.value().bytes;
                out.hip = buf_or.value();
                return out;
            }
            case BackendType::kMetal: {
#if defined(__APPLE__)
                auto buf_or = metal_->CreateBuffer(device_index_, bytes);
                if (!buf_or.ok())
                    return buf_or.status();
                GpuBuffer out;
                out.backend = backend_type_;
                out.device_index = device_index_;
                out.bytes = buf_or.value().bytes;
                out.metal = buf_or.value();
                return out;
#else
                return Status::Unavailable(
                    "Metal backend unavailable on this platform");
#endif
            }
            case BackendType::kCPU:
                return Status::Unavailable("GPU backend not selected");
        }
        return Status::Unavailable("Unsupported backend");
    }

    Status ReleaseBuffer(GpuBuffer* buffer) {
        if (!buffer)
            return Status::OK();
        switch (buffer->backend) {
            case BackendType::kOpenCL: {
                return opencl_->ReleaseBuffer(&buffer->opencl);
            }
            case BackendType::kCUDA: {
                return cuda_->ReleaseBuffer(&buffer->cuda);
            }
            case BackendType::kHIP: {
                return hip_->ReleaseBuffer(&buffer->hip);
            }
            case BackendType::kMetal: {
#if defined(__APPLE__)
                return metal_->ReleaseBuffer(&buffer->metal);
#else
                return Status::Unavailable(
                    "Metal backend unavailable on this platform");
#endif
            }
            case BackendType::kCPU:
                return Status::OK();
        }
        return Status::OK();
    }

    Status WriteBuffer(const GpuBuffer& buffer,
                       const void* data,
                       size_t bytes) {
        if (bytes > buffer.bytes) {
            return Status::Invalid("Write exceeds buffer size");
        }
        if (bytes > 0 && !data) {
            return Status::Invalid("Write data pointer is null");
        }
        switch (buffer.backend) {
            case BackendType::kOpenCL:
                return opencl_->WriteBuffer(buffer.device_index, buffer.opencl,
                                            data, bytes);
            case BackendType::kCUDA:
                return cuda_->WriteBuffer(buffer.device_index, buffer.cuda,
                                          data, bytes);
            case BackendType::kHIP:
                return hip_->WriteBuffer(buffer.device_index, buffer.hip, data,
                                         bytes);
            case BackendType::kMetal:
#if defined(__APPLE__)
                return metal_->WriteBuffer(buffer.device_index, buffer.metal,
                                           data, bytes);
#else
                return Status::Unavailable(
                    "Metal backend unavailable on this platform");
#endif
            case BackendType::kCPU:
                return Status::Unavailable("GPU backend not selected");
        }
        return Status::Unavailable("Unsupported backend");
    }

    Status ReadBuffer(const GpuBuffer& buffer, void* data, size_t bytes) {
        if (bytes > buffer.bytes) {
            return Status::Invalid("Read exceeds buffer size");
        }
        if (bytes > 0 && !data) {
            return Status::Invalid("Read data pointer is null");
        }
        switch (buffer.backend) {
            case BackendType::kOpenCL:
                return opencl_->ReadBuffer(buffer.device_index, buffer.opencl,
                                           data, bytes);
            case BackendType::kCUDA:
                return cuda_->ReadBuffer(buffer.device_index, buffer.cuda, data,
                                         bytes);
            case BackendType::kHIP:
                return hip_->ReadBuffer(buffer.device_index, buffer.hip, data,
                                        bytes);
            case BackendType::kMetal:
#if defined(__APPLE__)
                return metal_->ReadBuffer(buffer.device_index, buffer.metal,
                                          data, bytes);
#else
                return Status::Unavailable(
                    "Metal backend unavailable on this platform");
#endif
            case BackendType::kCPU:
                return Status::Unavailable("GPU backend not selected");
        }
        return Status::Unavailable("Unsupported backend");
    }

    Status WriteBufferFromDouble(const GpuBuffer& buffer,
                                 const double* data,
                                 size_t count) {
        if (use_fp64_) {
            return WriteBuffer(buffer, data, count * sizeof(double));
        }
        std::vector<float> tmp(count);
        for (size_t i = 0; i < count; ++i)
            tmp[i] = static_cast<float>(data[i]);
        return WriteBuffer(buffer, tmp.data(), tmp.size() * sizeof(float));
    }

    StatusOr<std::vector<double>> ReadBufferToDouble(const GpuBuffer& buffer,
                                                     size_t count) {
        std::vector<double> out(count, 0.0);
        if (use_fp64_) {
            Status status =
                ReadBuffer(buffer, out.data(), count * sizeof(double));
            if (!status.ok())
                return status;
            return out;
        }
        std::vector<float> tmp(count, 0.0f);
        Status status = ReadBuffer(buffer, tmp.data(), count * sizeof(float));
        if (!status.ok())
            return status;
        for (size_t i = 0; i < count; ++i)
            out[i] = static_cast<double>(tmp[i]);
        return out;
    }

    StatusOr<bool> TryBlasMatmul(const GpuBuffer& a,
                                 const GpuBuffer& b,
                                 const GpuBuffer& c,
                                 int64_t m,
                                 int64_t n,
                                 int64_t k) {
        Status status = EnsureInitialized();
        if (!status.ok())
            return status;
        switch (backend_type_) {
            case BackendType::kCUDA:
                return cuda_->BlasMatmul(a.device_index, a.cuda, b.cuda, c.cuda,
                                         m, n, k, use_fp64_);
            case BackendType::kHIP:
                return hip_->BlasMatmul(a.device_index, a.hip, b.hip, c.hip, m,
                                        n, k, use_fp64_);
            case BackendType::kOpenCL:
                return opencl_->BlasMatmul(a.device_index, a.opencl, b.opencl,
                                           c.opencl, m, n, k, use_fp64_);
            case BackendType::kMetal:
#if defined(__APPLE__)
                return metal_->BlasMatmul(a.device_index, a.metal, b.metal,
                                          c.metal, m, n, k, use_fp64_);
#else
                return Status::Unavailable(
                    "Metal backend unavailable on this platform");
#endif
            case BackendType::kCPU:
                return Status::Unavailable("BLAS unavailable for backend");
        }
        return Status::Unavailable("BLAS unavailable for backend");
    }

    StatusOr<bool> TryBlasCopy(const GpuBuffer& src,
                               const GpuBuffer& dst,
                               int64_t count) {
        Status status = EnsureInitialized();
        if (!status.ok())
            return status;
        switch (backend_type_) {
            case BackendType::kCUDA:
                return cuda_->BlasCopy(src.device_index, src.cuda, dst.cuda,
                                       count, use_fp64_);
            case BackendType::kHIP:
                return hip_->BlasCopy(src.device_index, src.hip, dst.hip, count,
                                      use_fp64_);
            case BackendType::kOpenCL:
                return opencl_->BlasCopy(src.device_index, src.opencl,
                                         dst.opencl, count, use_fp64_);
            case BackendType::kMetal:
#if defined(__APPLE__)
                return metal_->BlasCopy(src.device_index, src.metal, dst.metal,
                                        count, use_fp64_);
#else
                return Status::Unavailable(
                    "Metal backend unavailable on this platform");
#endif
            case BackendType::kCPU:
                return Status::Unavailable("BLAS unavailable for backend");
        }
        return Status::Unavailable("BLAS unavailable for backend");
    }

    StatusOr<bool> TryBlasAxpy(const GpuBuffer& x,
                               const GpuBuffer& y,
                               int64_t count,
                               double alpha) {
        Status status = EnsureInitialized();
        if (!status.ok())
            return status;
        switch (backend_type_) {
            case BackendType::kCUDA:
                return cuda_->BlasAxpy(x.device_index, x.cuda, y.cuda, count,
                                       alpha, use_fp64_);
            case BackendType::kHIP:
                return hip_->BlasAxpy(x.device_index, x.hip, y.hip, count,
                                      alpha, use_fp64_);
            case BackendType::kOpenCL:
                return opencl_->BlasAxpy(x.device_index, x.opencl, y.opencl,
                                         count, alpha, use_fp64_);
            case BackendType::kMetal:
#if defined(__APPLE__)
                return metal_->BlasAxpy(x.device_index, x.metal, y.metal, count,
                                        alpha, use_fp64_);
#else
                return Status::Unavailable(
                    "Metal backend unavailable on this platform");
#endif
            case BackendType::kCPU:
                return Status::Unavailable("BLAS unavailable for backend");
        }
        return Status::Unavailable("BLAS unavailable for backend");
    }

    StatusOr<GpuKernel> GetKernel(const KernelSpec& spec) {
        Status status = EnsureInitialized();
        if (!status.ok())
            return status;
        if (spec.name.empty()) {
            return Status::Invalid("Kernel spec is missing");
        }
        const KernelDefinition* def = FindKernelDefinition(spec.name);
        if (!def) {
            return Status::Invalid("Unknown kernel: " + std::string(spec.name));
        }
        const std::string kernel_name(spec.name);
        const std::string key = KernelCacheKey(kernel_name);
        {
            std::lock_guard<std::mutex> lock(cache_mu_);
            auto it = kernel_cache_.find(key);
            if (it != kernel_cache_.end())
                return it->second;
        }

        const std::string path = KernelPath(std::string(def->file));
        if (path.empty()) {
            return Status::Unavailable("Kernel path not found");
        }

        GpuKernel kernel;
        switch (backend_type_) {
            case BackendType::kOpenCL: {
                auto kernels_or =
                    opencl_->BuildKernelsFromFile(path, kernel_name);
                if (!kernels_or.ok())
                    return kernels_or.status();
                kernel = WrapKernel(kernels_or.value());
                break;
            }
            case BackendType::kCUDA: {
                auto kernels_or =
                    cuda_->BuildKernelsFromFile(path, kernel_name);
                if (!kernels_or.ok())
                    return kernels_or.status();
                kernel = WrapKernel(kernels_or.value());
                break;
            }
            case BackendType::kHIP: {
                auto kernels_or = hip_->BuildKernelsFromFile(path, kernel_name);
                if (!kernels_or.ok())
                    return kernels_or.status();
                kernel = WrapKernel(kernels_or.value());
                break;
            }
            case BackendType::kMetal: {
#if defined(__APPLE__)
                auto kernels_or =
                    metal_->BuildKernelsFromFile(path, kernel_name);
                if (!kernels_or.ok())
                    return kernels_or.status();
                kernel = WrapKernel(kernels_or.value());
                break;
#else
                return Status::Unavailable(
                    "Metal backend unavailable on this platform");
#endif
            }
            case BackendType::kCPU:
                return Status::Unavailable("GPU backend not selected");
        }

        kernel.backend = backend_type_;
        kernel.name = kernel_name;
        kernel.device_index = device_index_;

        {
            std::lock_guard<std::mutex> lock(cache_mu_);
            kernel_cache_[key] = kernel;
        }
        return kernel;
    }

    Status LaunchKernel(const GpuKernel& kernel,
                        const LaunchConfig& cfg,
                        const std::vector<GpuArg>& args) {
        switch (kernel.backend) {
            case BackendType::kOpenCL: {
                std::vector<OpenCLKernelArg> oargs;
                oargs.reserve(args.size());
                for (const auto& arg : args) {
                    if (arg.kind == GpuArg::Kind::kBuffer) {
                        oargs.push_back(
                            OpenCLKernelArg::Mem(arg.buffer->opencl.mem));
                    } else {
                        oargs.push_back(OpenCLKernelArg::Value(
                            arg.value.data(), arg.value.size()));
                    }
                }
                OpenCLLaunchConfig config;
                config.dims = cfg.dims;
                config.global[0] = cfg.grid[0] * cfg.block[0];
                config.global[1] = cfg.grid[1] * cfg.block[1];
                config.global[2] = cfg.grid[2] * cfg.block[2];
                config.local[0] = cfg.block[0];
                config.local[1] = cfg.block[1];
                config.local[2] = cfg.block[2];
                config.use_local = cfg.use_local;
                return opencl_->LaunchKernel(kernel.opencl, config, oargs);
            }
            case BackendType::kCUDA: {
                std::vector<CudaKernelArg> cargs;
                cargs.reserve(args.size());
                for (const auto& arg : args) {
                    if (arg.kind == GpuArg::Kind::kBuffer) {
                        cargs.push_back(
                            CudaKernelArg::Device(arg.buffer->cuda.ptr));
                    } else {
                        cargs.push_back(CudaKernelArg::Value(arg.value.data(),
                                                             arg.value.size()));
                    }
                }
                CudaLaunchConfig config;
                config.grid[0] = cfg.grid[0];
                config.grid[1] = cfg.grid[1];
                config.grid[2] = cfg.grid[2];
                config.block[0] = cfg.block[0];
                config.block[1] = cfg.block[1];
                config.block[2] = cfg.block[2];
                return cuda_->LaunchKernel(kernel.cuda, config, cargs);
            }
            case BackendType::kHIP: {
                std::vector<HipKernelArg> hargs;
                hargs.reserve(args.size());
                for (const auto& arg : args) {
                    if (arg.kind == GpuArg::Kind::kBuffer) {
                        hargs.push_back(
                            HipKernelArg::Device(arg.buffer->hip.ptr));
                    } else {
                        hargs.push_back(HipKernelArg::Value(arg.value.data(),
                                                            arg.value.size()));
                    }
                }
                HipLaunchConfig config;
                config.grid[0] = cfg.grid[0];
                config.grid[1] = cfg.grid[1];
                config.grid[2] = cfg.grid[2];
                config.block[0] = cfg.block[0];
                config.block[1] = cfg.block[1];
                config.block[2] = cfg.block[2];
                return hip_->LaunchKernel(kernel.hip, config, hargs);
            }
            case BackendType::kMetal: {
#if defined(__APPLE__)
                std::vector<MetalKernelArg> margs;
                margs.reserve(args.size());
                for (const auto& arg : args) {
                    if (arg.kind == GpuArg::Kind::kBuffer) {
                        margs.push_back(
                            MetalKernelArg::Buffer(arg.buffer->metal.handle));
                    } else {
                        margs.push_back(MetalKernelArg::Value(
                            arg.value.data(), arg.value.size()));
                    }
                }
                MetalLaunchConfig config;
                config.grid[0] = cfg.grid[0] * cfg.block[0];
                config.grid[1] = cfg.grid[1] * cfg.block[1];
                config.grid[2] = cfg.grid[2] * cfg.block[2];
                config.threads[0] = cfg.block[0];
                config.threads[1] = cfg.block[1];
                config.threads[2] = cfg.block[2];
                config.use_threads = cfg.use_local;
                return metal_->LaunchKernel(kernel.metal, config, margs);
#else
                return Status::Unavailable(
                    "Metal backend unavailable on this platform");
#endif
            }
            case BackendType::kCPU:
                return Status::Unavailable("GPU backend not selected");
        }
        return Status::Unavailable("Unsupported backend");
    }

   private:
    GpuExecutor() = default;

    std::string KernelPath(const std::string& file_base) const {
        if (kernel_dir_.empty())
            return "";
        std::string ext;
        switch (backend_type_) {
            case BackendType::kOpenCL:
                ext = ".cl";
                break;
            case BackendType::kCUDA:
                ext = ".cu";
                break;
            case BackendType::kHIP:
                ext = ".hip";
                break;
            case BackendType::kMetal:
                ext = ".metal";
                break;
            case BackendType::kCPU:
                return "";
        }
        return (std::filesystem::path(kernel_dir_) / (file_base + ext))
            .string();
    }

    std::string KernelCacheKey(const std::string& name) const {
        std::ostringstream key;
        key << BackendTypeName(backend_type_) << ":" << device_index_ << ":"
            << name;
        return key.str();
    }

    std::string FindKernelDir(BackendType backend) const {
        if (const char* env = std::getenv("LATTICE_KERNEL_DIR")) {
            return env;
        }
        std::string folder;
        switch (backend) {
            case BackendType::kOpenCL:
                folder = "OpenCL";
                break;
            case BackendType::kCUDA:
                folder = "CUDA";
                break;
            case BackendType::kHIP:
                folder = "HIP";
                break;
            case BackendType::kMetal:
                folder = "Metal";
                break;
            case BackendType::kCPU:
                return "";
        }
        std::filesystem::path cwd = std::filesystem::current_path();
        for (int depth = 0; depth < 4; ++depth) {
            std::filesystem::path candidate = cwd / folder;
            if (std::filesystem::exists(candidate))
                return candidate.string();
            if (!cwd.has_parent_path())
                break;
            cwd = cwd.parent_path();
        }
        return "";
    }

    template <typename T>
    void AssignKernelHandle(GpuKernel* out, const T& kernel) const {
        if constexpr (std::is_same_v<T, OpenCLKernel>) {
            out->opencl = kernel;
        } else if constexpr (std::is_same_v<T, CudaKernel>) {
            out->cuda = kernel;
        } else if constexpr (std::is_same_v<T, HipKernel>) {
            out->hip = kernel;
#if defined(__APPLE__)
        } else if constexpr (std::is_same_v<T, MetalKernel>) {
            out->metal = kernel;
#endif
        }
    }

    template <typename T>
    GpuKernel WrapKernel(const std::vector<T>& kernels) const {
        for (const auto& kernel : kernels) {
            if (kernel.device_index == device_index_) {
                GpuKernel out;
                out.backend = backend_type_;
                out.device_index = device_index_;
                out.name = kernel.name;
                AssignKernelHandle(&out, kernel);
                return out;
            }
        }
        if (!kernels.empty()) {
            GpuKernel out;
            out.backend = backend_type_;
            out.device_index = device_index_;
            out.name = kernels.front().name;
            AssignKernelHandle(&out, kernels.front());
            return out;
        }
        return {};
    }

    BackendType backend_type_ = BackendType::kCPU;
    const OpenCLBackend* opencl_ = nullptr;
    const CudaBackend* cuda_ = nullptr;
    const HipBackend* hip_ = nullptr;
#if defined(__APPLE__)
    const MetalBackend* metal_ = nullptr;
#endif
    int device_index_ = 0;
    int device_count_ = 0;
    bool use_fp64_ = false;
    DeviceCapabilities device_caps_{};
    ExecutionConfig exec_config_{};
    KernelDispatchKey dispatch_key_{};
    bool initialized_ = false;
    Status init_status_ = Status::OK();
    std::string kernel_dir_;
    std::mutex mu_;
    std::mutex cache_mu_;
    std::unordered_map<std::string, GpuKernel> kernel_cache_;
};

BufferCleanup::~BufferCleanup() {
    for (auto* buf : buffers_) {
        exec_.ReleaseBuffer(buf);
    }
}

uint32_t KernelDType(const GpuExecutor& exec, DType elem_type) {
    (void)elem_type;
    if (exec.UseFp64()) {
        return static_cast<uint32_t>(cuda::DTypeCode::kF64);
    }
    return static_cast<uint32_t>(cuda::DTypeCode::kF32);
}

bool NeedsFp64(DType elem_type) {
    return elem_type == DType::kF64;
}

uint32_t KernelFlags(const ExecutionConfig& cfg,
                     bool vectorize,
                     bool use_fp64) {
    uint32_t flags = 0;
    if (vectorize && !use_fp64 && cfg.enable_vectorize) {
        flags |= cuda::kKernelFlagVectorize;
    }
    if (cfg.enable_fast_math) {
        flags |= cuda::kKernelFlagFastMath;
    }
    if (cfg.enable_mixed_precision && use_fp64) {
        flags |= cuda::kKernelFlagMixedPrecision;
    }
    return flags;
}

uint32_t TileFromKernelName(std::string_view name, uint32_t fallback) {
    if (name.find("_t32") != std::string_view::npos) {
        return 32;
    }
    if (name.find("_t16") != std::string_view::npos) {
        return 16;
    }
    if (name.find("_t8") != std::string_view::npos) {
        return 8;
    }
    return fallback;
}

uint32_t SelectTile(const DeviceCapabilities& caps,
                    uint32_t preferred,
                    size_t elem_bytes,
                    size_t local_bytes_per_tile,
                    bool prefer_small,
                    const std::vector<uint32_t>& candidates) {
    uint32_t limit = preferred;
    if (prefer_small && limit > 16) {
        limit = 16;
    }
    auto pick_tile = [&](auto begin, auto end) {
        for (auto it = begin; it != end; ++it) {
            uint32_t tile = *it;
            if (tile > limit)
                continue;
            size_t local_bytes =
                local_bytes_per_tile * tile * tile * elem_bytes;
            if (TileFits(caps, tile, local_bytes)) {
                return tile;
            }
        }
        return uint32_t{0};
    };
    return prefer_small ? pick_tile(candidates.rbegin(), candidates.rend())
                        : pick_tile(candidates.begin(), candidates.end());
}

uint32_t SelectMatmulTile(const DeviceCapabilities& caps,
                          uint32_t preferred,
                          size_t elem_bytes,
                          bool prefer_small) {
    const std::vector<uint32_t> candidates = {32, 16, 8};
    return SelectTile(caps, preferred, elem_bytes, 2, prefer_small, candidates);
}

uint32_t SelectTransposeTile(const DeviceCapabilities& caps,
                             uint32_t preferred,
                             size_t elem_bytes,
                             bool prefer_small) {
    const std::vector<uint32_t> candidates = {16, 8};
    uint32_t limit = prefer_small ? std::min(preferred, 16u) : preferred;
    auto pick_tile = [&](auto begin, auto end) {
        for (auto it = begin; it != end; ++it) {
            uint32_t tile = *it;
            if (tile > limit)
                continue;
            size_t local_bytes =
                static_cast<size_t>(tile) * (tile + 1) * elem_bytes;
            if (TileFits(caps, tile, local_bytes)) {
                return tile;
            }
        }
        return uint32_t{0};
    };
    return prefer_small ? pick_tile(candidates.rbegin(), candidates.rend())
                        : pick_tile(candidates.begin(), candidates.end());
}

uint32_t SelectConv2dTile(const DeviceCapabilities& caps,
                          uint32_t preferred,
                          size_t elem_bytes,
                          bool prefer_small) {
    (void)elem_bytes;
    const std::vector<uint32_t> candidates = {16, 8};
    uint32_t limit = prefer_small ? std::min(preferred, 16u) : preferred;
    auto pick_tile = [&](auto begin, auto end) {
        for (auto it = begin; it != end; ++it) {
            uint32_t tile = *it;
            if (tile > limit)
                continue;
            if (TileFits(caps, tile, 0)) {
                return tile;
            }
        }
        return uint32_t{0};
    };
    return prefer_small ? pick_tile(candidates.rbegin(), candidates.rend())
                        : pick_tile(candidates.begin(), candidates.end());
}

bool FillParamArray(uint64_t* dst,
                    size_t dst_len,
                    const std::vector<int64_t>& src) {
    if (dst_len == 0)
        return false;
    if (src.size() > dst_len)
        return false;
    for (size_t i = 0; i < dst_len; ++i) {
        dst[i] = i < src.size() ? static_cast<uint64_t>(src[i]) : 0;
    }
    return true;
}

void LogGpuError(BackendType backend,
                 const Status& status,
                 const std::string& op) {
    if (!BackendVerboseEnabled(backend))
        return;
    LogRecord record;
    record.level = LogLevel::kWarn;
    record.backend = backend;
    record.kind = BackendErrorKind::kRuntime;
    record.message = status.message;
    record.operation = op;
    record.error_code = status.backend_code;
    record.error_name = status.backend_error_name;
    LogBackend(record);
}

std::optional<Value> BuildDenseTensor(const std::vector<int64_t>& shape,
                                      DType elem_type,
                                      const std::vector<double>& data) {
    Value out = Value::Tensor(shape, elem_type, 0.0);
    if (static_cast<size_t>(out.tensor.size) != data.size())
        return std::nullopt;
    for (size_t i = 0; i < data.size(); ++i) {
        out.tensor.Data()[static_cast<int64_t>(i)] = data[i];
    }
    out.tensor.elem_type = elem_type;
    return out;
}

}  // namespace

// These operation groups share the private executor and helpers defined above.
#include "tensor_gpu_ops/elementwise_reduce.inc"
#include "tensor_gpu_ops/tensor_ops.inc"
#include "tensor_gpu_ops/linear_algebra.inc"
#include "tensor_gpu_ops/statistics.inc"

}  // namespace lattice::runtime
