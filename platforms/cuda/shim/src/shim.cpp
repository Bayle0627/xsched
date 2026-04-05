#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <sstream>
#include <string>
#include <vector>

#include "xsched/hint.h"
#include "xsched/xqueue.h"
#include "xsched/utils/map.h"
#include "xsched/protocol/def.h"
#include "xsched/preempt/hal/hw_queue.h"
#include "xsched/preempt/xqueue/xqueue.h"
#include "xsched/cuda/hal.h"
#include "xsched/cuda/shim/shim.h"
#include "xsched/cuda/hal/common/levels.h"
#include "xsched/cuda/hal/level1/cuda_queue.h"
#include "xsched/cuda/hal/common/cuda_command.h"
#include "xsched/cuda/shim/xctrl.h"

using namespace xsched::preempt;

namespace xsched::cuda
{

static utils::ObjectMap<CUevent, std::shared_ptr<CudaEventRecordCommand>> g_events;
static std::atomic_bool g_cuda_xqueue_reject_calls{false};

namespace {

int64_t MapPreemptModeToLevel(int preempt_mode)
{
    switch (preempt_mode)
    {
    case PREEMPT_MODE_STOP_SUBMISSION:
        return kPreemptLevelBlock;
    case PREEMPT_MODE_DEACTIVATE:
        return kPreemptLevelDeactivate;
    case PREEMPT_MODE_INTERRUPT:
        return kPreemptLevelInterrupt;
    default:
        return kPreemptLevelBlock;
    }
}

bool LaunchTraceEnabled()
{
    static bool enabled = []() {
        const char *v = std::getenv("XSCHED_TRACE_LAUNCH");
        return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
    }();
    return enabled;
}

const char *LaunchTraceFilePath()
{
    static const char *path = std::getenv("XSCHED_TRACE_LAUNCH_FILE");
    return path;
}

const char *KernelArgMode(void **params, void **extra)
{
    if (params != nullptr && extra == nullptr) return "params";
    if (params == nullptr && extra != nullptr) return "extra";
    if (params != nullptr && extra != nullptr) return "both";
    return "none";
}

std::string LaunchExAttrSummary(const CUlaunchConfig *config)
{
    if (config == nullptr || config->attrs == nullptr || config->numAttrs == 0) return "[]";
    std::ostringstream oss;
    oss << "[";
    for (unsigned int i = 0; i < config->numAttrs; ++i) {
        if (i > 0) oss << ",";
        oss << static_cast<int>(config->attrs[i].id);
    }
    oss << "]";
    return oss.str();
}

void EmitLaunchTraceLine(const std::string &line)
{
    const char *path = LaunchTraceFilePath();
    if (path != nullptr && path[0] != '\0') {
        FILE *fp = std::fopen(path, "a");
        if (fp != nullptr) {
            std::fprintf(fp, "%s\n", line.c_str());
            std::fclose(fp);
            return;
        }
        XWARN("failed to open XSCHED_TRACE_LAUNCH_FILE=%s, falling back to stderr", path);
    }
    XINFO("%s", line.c_str());
}

void TraceLaunchKernel(CUfunction f, CUstream stream, void **params, void **extra,
                       unsigned int gdx, unsigned int gdy, unsigned int gdz,
                       unsigned int bdx, unsigned int bdy, unsigned int bdz,
                       unsigned int shmem)
{
    if (!LaunchTraceEnabled()) return;
    std::ostringstream oss;
    oss << "TRACE cuLaunchKernel func=" << f
        << " stream=" << stream
        << " mode=" << KernelArgMode(params, extra)
        << " params=" << params
        << " extra=" << extra
        << " grid=[" << gdx << "," << gdy << "," << gdz << "]"
        << " block=[" << bdx << "," << bdy << "," << bdz << "]"
        << " shm=" << shmem;
    EmitLaunchTraceLine(oss.str());
}

void TraceLaunchKernelEx(const CUlaunchConfig *config, CUfunction f, void **params, void **extra)
{
    if (!LaunchTraceEnabled()) return;
    const char *mode = KernelArgMode(params, extra);
    unsigned int num_attrs = config == nullptr ? 0 : config->numAttrs;
    auto attr_summary = LaunchExAttrSummary(config);
    std::ostringstream oss;
    oss << "TRACE cuLaunchKernelEx func=" << f
        << " stream=" << (config == nullptr ? nullptr : config->hStream)
        << " mode=" << mode
        << " params=" << params
        << " extra=" << extra
        << " numAttrs=" << num_attrs
        << " attrIds=" << attr_summary;
    EmitLaunchTraceLine(oss.str());
}

} // namespace

CUDA_CTRL_FUNC uint64_t CudaXQueueCreate(CUstream stream,
                                         int preempt_mode,
                                         int64_t queue_length,
                                         int64_t sync_interval)
{
    XASSERT(stream != nullptr, "cannot enable xsched on the default stream");
    XResult res = XHintSetScheduler(kSchedulerAppManaged, kPolicyUnknown);
    XASSERT(res == kXSchedSuccess, "failed to select app-managed scheduler");

    HwQueueHandle hwq = 0;
    res = CudaQueueCreate(&hwq, stream);
    XASSERT(res == kXSchedSuccess && hwq != 0, "failed to create CUDA hwq for stream %p", stream);

    auto hwq_shptr = HwQueueManager::Get(hwq);
    XASSERT(hwq_shptr != nullptr, "failed to look up created hwq 0x" FMT_64X, hwq);

    int64_t level = MapPreemptModeToLevel(preempt_mode);
    if (level > hwq_shptr->GetMaxSupportedLevel()) {
        // DIFFERENCE FROM ORIGINAL SIRIUS: latest xsched exposes per-HAL capability limits,
        // so the compat layer clamps the requested mode instead of blindly forcing it.
        XWARN("requested preempt mode %d exceeds max supported level %d on stream %p; clamping",
              preempt_mode, hwq_shptr->GetMaxSupportedLevel(), stream);
        level = hwq_shptr->GetMaxSupportedLevel();
    }

    XQueueHandle xq = 0;
    res = XQueueCreate(&xq, hwq, level, kQueueCreateFlagNone);
    XASSERT(res == kXSchedSuccess && xq != 0,
            "failed to create xsched xq for hwq 0x" FMT_64X, hwq);

    res = XQueueSetLaunchConfig(xq, queue_length, sync_interval);
    XASSERT(res == kXSchedSuccess,
            "failed to configure launch settings for xq 0x" FMT_64X, xq);
    return xq;
}

CUDA_CTRL_FUNC void CudaXQueueDestroy(uint64_t handle)
{
    auto xq = XQueueManager::Get(handle);
    if (xq == nullptr) return;

    HwQueueHandle hwq = 0;
    auto hwq_shptr = xq->GetHwQueue();
    if (hwq_shptr != nullptr) hwq = hwq_shptr->GetHandle();

    XResult res = XQueueDestroy(handle);
    XASSERT(res == kXSchedSuccess, "failed to destroy xq 0x" FMT_64X, handle);
    if (hwq != 0) {
        res = HwQueueDestroy(hwq);
        XASSERT(res == kXSchedSuccess, "failed to destroy hwq 0x" FMT_64X, hwq);
    }
}

CUDA_CTRL_FUNC preempt::XQueue *CudaXQueueGet(uint64_t handle)
{
    return XQueueManager::Get(handle).get();
}

CUDA_CTRL_FUNC void CudaXQueuePreempt(CUstream stream, bool sync_hal_queue)
{
    auto xq = HwQueueManager::GetXQueue(GetHwQueueHandle(stream));
    if (xq == nullptr) return;
    XResult res = XQueueSuspend(xq->GetHandle(),
                                sync_hal_queue ? kQueueSuspendFlagSyncHwQueue
                                               : kQueueSuspendFlagNone);
    XASSERT(res == kXSchedSuccess, "failed to suspend xq 0x" FMT_64X, xq->GetHandle());
}

CUDA_CTRL_FUNC void CudaXQueueResume(CUstream stream, bool drop_commands)
{
    auto xq = HwQueueManager::GetXQueue(GetHwQueueHandle(stream));
    if (xq == nullptr) return;
    XResult res = XQueueResume(xq->GetHandle(),
                               drop_commands ? kQueueResumeFlagDropCommands
                                             : kQueueResumeFlagNone);
    XASSERT(res == kXSchedSuccess, "failed to resume xq 0x" FMT_64X, xq->GetHandle());
}

CUDA_CTRL_FUNC void CudaSyncBlockingXQueues()
{
    WaitBlockingXQueues();
}

CUDA_CTRL_FUNC void CudaXQueueSetPriority(CUstream stream, Prio priority)
{
    auto xq = HwQueueManager::GetXQueue(GetHwQueueHandle(stream));
    if (xq == nullptr) return;
    XResult res = XHintPriority(xq->GetHandle(), priority);
    XASSERT(res == kXSchedSuccess, "failed to set priority on xq 0x" FMT_64X, xq->GetHandle());
}

CUDA_CTRL_FUNC void CudaXQueueSetBandwidth(CUstream stream, Bwidth bdw)
{
    auto xq = HwQueueManager::GetXQueue(GetHwQueueHandle(stream));
    if (xq == nullptr) return;
    // DIFFERENCE FROM ORIGINAL SIRIUS: latest xsched has no standalone bandwidth hint.
    // The closest upstream control is utilization, so the compat layer maps bandwidth to it.
    Utilization util = std::clamp<int32_t>(bdw, UTILIZATION_MIN, UTILIZATION_MAX);
    XResult res = XHintUtilization(xq->GetHandle(), util);
    XASSERT(res == kXSchedSuccess,
            "failed to set utilization hint on xq 0x" FMT_64X, xq->GetHandle());
}

CUDA_CTRL_FUNC void CudaXQueueSetReject(bool reject)
{
    g_cuda_xqueue_reject_calls.store(reject, std::memory_order_relaxed);
}

CUDA_CTRL_FUNC bool CudaXQueueQueryReject()
{
    return g_cuda_xqueue_reject_calls.load(std::memory_order_relaxed);
}

CUDA_CTRL_FUNC bool CudaXQueueSync(uint64_t handle)
{
    return XQueueWaitAll(handle) == kXSchedSuccess;
}

// --- NCCL stream guessing (no-op, NCCL abort is done via ProcessGroupNCCL) ---
CUDA_CTRL_FUNC void CudaGuessNcclBegin() {}
CUDA_CTRL_FUNC void CudaGuessNcclEnd() {}
CUDA_CTRL_FUNC bool CudaIsGuessNcclBegined() { return false; }
CUDA_CTRL_FUNC void CudaNcclSteamGet(std::vector<CUstream> &nccl_stream_ret) { nccl_stream_ret.clear(); }

void WaitBlockingXQueues()
{
    std::list<std::shared_ptr<XQueueWaitAllCommand>> wait_cmds;
    XResult res = XQueueManager::ForEach([&](std::shared_ptr<XQueue> xq)->XResult {
        auto hwq = xq->GetHwQueue();
        auto cuda_q = std::dynamic_pointer_cast<CudaQueueLv1>(hwq);
        if (cuda_q == nullptr) return kXSchedErrorUnknown;
        // does not need to wait a non-blocking stream
        if (cuda_q->GetStreamFlags() & CU_STREAM_NON_BLOCKING) return kXSchedSuccess;
        auto wait_cmd = xq->SubmitWaitAll();
        if (wait_cmd == nullptr) return kXSchedErrorUnknown;
        wait_cmds.push_back(wait_cmd);
        return kXSchedSuccess;
    });
    XASSERT(res == kXSchedSuccess, "Fail to submit wait all commands");
    for (auto &cmd : wait_cmds) cmd->Wait();
}

CUresult XLaunchKernel(CUfunction f,
                       unsigned int gdx, unsigned int gdy, unsigned int gdz,
                       unsigned int bdx, unsigned int bdy, unsigned int bdz,
                       unsigned int shmem, CUstream stream, void **params, void **extra)
{
    XDEBG("XLaunchKernel(func: %p, stream: %p, grid: [%u, %u, %u], block: [%u, %u, %u], "
          "shm: %u, params: %p, extra: %p)", f, stream, gdx, gdy, gdz, bdx, bdy, bdz,
          shmem, params, extra);
    TraceLaunchKernel(f, stream, params, extra, gdx, gdy, gdz, bdx, bdy, bdz, shmem);
    if (CudaXQueueQueryReject()) return CUDA_SUCCESS;

    if (stream == nullptr) {
        WaitBlockingXQueues();
        auto kernel = std::make_shared<CudaKernelLaunchCommand>(
            f, gdx, gdy, gdz, bdx, bdy, bdz, shmem, params, extra, false);
        return DirectLaunch(kernel, stream);
    }

    auto xq = HwQueueManager::GetXQueue(GetHwQueueHandle(stream));
    auto kernel = std::make_shared<CudaKernelLaunchCommand>(
        f, gdx, gdy, gdz, bdx, bdy, bdz, shmem, params, extra, xq != nullptr);

    if (xq == nullptr) return DirectLaunch(kernel, stream);
    xq->Submit(kernel);
    return CUDA_SUCCESS;
}

CUresult XLaunchKernelEx(const CUlaunchConfig *config, CUfunction f, void **params, void **extra)
{
    XDEBG("XLaunchKernelEx(cfg: %p, func: %p, params: %p, extra: %p)", config, f, params, extra);
    TraceLaunchKernelEx(config, f, params, extra);
    if (CudaXQueueQueryReject()) return CUDA_SUCCESS;
    // DIFFERENCE FROM ORIGINAL SIRIUS: old Sirius forwarded cuLaunchKernelEx straight to CUDA.
    // The latest VRAM compat path intentionally queues LaunchEx on registered streams as well.
    if (config == nullptr) return Driver::LaunchKernelEx(config, f, params, extra);

    CUstream stream = config->hStream;

    if (stream == nullptr) {
        WaitBlockingXQueues();
        auto kernel = std::make_shared<CudaKernelLaunchExCommand>(config, f, params, extra, false);
        return DirectLaunch(kernel, stream);
    }
    
    auto xq = HwQueueManager::GetXQueue(GetHwQueueHandle(stream));
    auto kn = std::make_shared<CudaKernelLaunchExCommand>(config, f, params, extra, xq != nullptr);

    if (xq == nullptr) return DirectLaunch(kn, stream);
    xq->Submit(kn);
    return CUDA_SUCCESS;
}

CUresult XLaunchHostFunc(CUstream stream, CUhostFn fn, void *data)
{
    if (CudaXQueueQueryReject()) return CUDA_SUCCESS;
    if (stream == 0) {
        WaitBlockingXQueues();
        return Driver::LaunchHostFunc(stream, fn, data);
    }
    auto xq = HwQueueManager::GetXQueue(GetHwQueueHandle(stream));
    if (xq == nullptr) return Driver::LaunchHostFunc(stream, fn, data);
    auto hw_cmd = std::make_shared<CudaHostFuncCommand>(fn, data);
    xq->Submit(hw_cmd);
    return CUDA_SUCCESS;
}

CUresult XEventQuery(CUevent event)
{
    XDEBG("XEventQuery(event: %p)", event);
    if (event == nullptr) return Driver::EventQuery(event);
    auto xevent = g_events.Get(event, nullptr);
    if (xevent == nullptr) return Driver::EventQuery(event);

    auto state = xevent->GetState();
    if (state >= kCommandStateCompleted) return CUDA_SUCCESS;
    return CUDA_ERROR_NOT_READY;
}

CUresult XEventRecord(CUevent event, CUstream stream)
{
    XDEBG("XEventRecord(event: %p, stream: %p)", event, stream);
    if (CudaXQueueQueryReject()) return CUDA_SUCCESS;
    if (event == nullptr) return Driver::EventRecord(event, stream);

    CUresult result;
    auto xevent = std::make_shared<CudaEventRecordCommand>(event);

    if (stream == nullptr) {
        WaitBlockingXQueues();
        result = Driver::EventRecord(event, stream);
    } else {
        auto xq = HwQueueManager::GetXQueue(GetHwQueueHandle(stream));
        if (xq == nullptr) {
            result = Driver::EventRecord(event, stream);
        } else {
            xq->Submit(xevent);
            result = CUDA_SUCCESS;
        }
    }

    g_events.Add(event, xevent);
    return result;
}

CUresult XEventRecordWithFlags(CUevent event, CUstream stream, unsigned int flags)
{
    XDEBG("XEventRecordWithFlags(event: %p, stream: %p, flags: %u)", event, stream, flags);
    if (CudaXQueueQueryReject()) return CUDA_SUCCESS;
    if (event == nullptr) return Driver::EventRecordWithFlags(event, stream, flags);

    CUresult result;
    auto xevent = std::make_shared<CudaEventRecordWithFlagsCommand>(event, flags);

    if (stream == nullptr) {
        WaitBlockingXQueues();
        result = Driver::EventRecordWithFlags(event, stream, flags);
    } else {
        auto xq = HwQueueManager::GetXQueue(GetHwQueueHandle(stream));
        if (xq == nullptr) {
            result = Driver::EventRecordWithFlags(event, stream, flags);
        } else {
            xq->Submit(xevent);
            result = CUDA_SUCCESS;
        }
    }

    g_events.Add(event, xevent);
    return result;
}

CUresult XEventSynchronize(CUevent event)
{
    XDEBG("XEventSynchronize(event: %p)", event);
    if (event == nullptr) return Driver::EventSynchronize(event);

    auto xevent = g_events.Get(event, nullptr);
    if (xevent == nullptr) return Driver::EventSynchronize(event);

    xevent->Wait();
    return CUDA_SUCCESS;
}

CUresult XStreamWaitEvent(CUstream stream, CUevent event, unsigned int flags)
{
    XDEBG("XStreamWaitEvent(stream: %p, event: %p, flags: %u)", stream, event, flags);
    if (CudaXQueueQueryReject()) return CUDA_SUCCESS;
    if (event == nullptr)return Driver::StreamWaitEvent(stream, event, flags);

    auto xevent = g_events.Get(event, nullptr);
    // the event is not recorded yet
    if (xevent == nullptr) return Driver::StreamWaitEvent(stream, event, flags);

    if (stream == nullptr) {
        // sync a event on default stream
        WaitBlockingXQueues();
        xevent->Wait();
        return Driver::StreamWaitEvent(stream, event, flags);
    }

    auto xq = HwQueueManager::GetXQueue(GetHwQueueHandle(stream));
    if (xq == nullptr) {
        // waiting stream is not an xqueue
        if (xevent->GetXQueueHandle() == 0) {
            // the event is not recorded on an xqueue
            return Driver::StreamWaitEvent(stream, event, flags);
        }
        xevent->Wait();
        return CUDA_SUCCESS;
    }

    auto cmd = std::make_shared<CudaEventWaitCommand>(xevent, flags);
    xq->Submit(cmd);
    return CUDA_SUCCESS;
}

CUresult XEventDestroy(CUevent event)
{
    XDEBG("XEventDestroy(event: %p)", event);
    if (event == nullptr) return Driver::EventDestroy(event);

    auto xevent = g_events.DoThenDel(event, nullptr, [](auto xevent) {
        // https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EVENT.html#group__CUDA__EVENT_1g593ec73a8ec5a5fc031311d3e4dca1ef
        // According to CUDA driver API documentation, if the event is waiting in XQueues,
        // we should not destroy it immediately. Instead, we shall set a flag to destroy
        // the CUevent in the destructor of the xevent.
        xevent->DestroyEvent();
    });
    if (xevent == nullptr) return Driver::EventDestroy(event);
    return CUDA_SUCCESS;
}

CUresult XEventDestroy_v2(CUevent event)
{
    XDEBG("XEventDestroy_v2(event: %p)", event);
    if (event == nullptr) return Driver::EventDestroy_v2(event);

    auto xevent = g_events.DoThenDel(event, nullptr, [](auto xevent) {
        // Same as XEventDestroy.
        xevent->DestroyEvent();
    });
    if (xevent == nullptr) return Driver::EventDestroy_v2(event);
    return CUDA_SUCCESS;
}

CUresult XStreamSynchronize(CUstream stream)
{
    XDEBG("XStreamSynchronize(stream: %p)", stream);
    auto xq = HwQueueManager::GetXQueue(GetHwQueueHandle(stream));
    if (xq == nullptr) return Driver::StreamSynchronize(stream);
    xq->WaitAll();
    return CUDA_SUCCESS;
}

CUresult XStreamQuery(CUstream stream)
{
    XDEBG("XStreamQuery(stream: %p)", stream);
    auto xq = HwQueueManager::GetXQueue(GetHwQueueHandle(stream));
    if (xq == nullptr) Driver::StreamQuery(stream);

    switch (xq->Query())
    {
    case kQueueStateIdle:
        return CUDA_SUCCESS;
    case kQueueStateReady:
        return CUDA_ERROR_NOT_READY;
    default:
        return Driver::StreamQuery(stream);
    }
}
CUresult XCtxSynchronize()
{
    XDEBG("XCtxSynchronize()");
    XQueueManager::ForEachWaitAll();
    return Driver::CtxSynchronize();
}

CUresult XStreamCreate(CUstream *stream, unsigned int flags)
{
    CUresult res = Driver::StreamCreate(stream, flags);
    if (res != CUDA_SUCCESS) return res;
    XQueueManager::AutoCreate([&](HwQueueHandle *hwq) { return CudaQueueCreate(hwq, *stream); });
    XDEBG("XStreamCreate(stream: %p, flags: 0x%x)", *stream, flags);
    return res;
}

CUresult XStreamCreateWithPriority(CUstream *stream, unsigned int flags, int priority)
{
    CUresult res = Driver::StreamCreateWithPriority(stream, flags, priority);
    if (res != CUDA_SUCCESS) return res;
    XQueueManager::AutoCreate([&](HwQueueHandle *hwq) { return CudaQueueCreate(hwq, *stream); });
    XDEBG("XStreamCreateWithPriority(stream: %p, flags: 0x%x, priority: %d)",
          *stream, flags, priority);
    return res;
}

CUresult XStreamDestroy(CUstream stream)
{
    XDEBG("XStreamDestroy(stream: %p)", stream);
    XQueueManager::AutoDestroy(GetHwQueueHandle(stream));
    return Driver::StreamDestroy(stream);
}

CUresult XStreamDestroy_v2(CUstream stream)
{
    XDEBG("XStreamDestroy_v2(stream: %p)", stream);
    XQueueManager::AutoDestroy(GetHwQueueHandle(stream));
    return Driver::StreamDestroy_v2(stream);
}

} // namespace xsched::cuda
