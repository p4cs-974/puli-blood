#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <poll.h>

#define MAX_PIPES 64

typedef struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLResidencySet> resident; // every buffer, so that the first request does not wait for the weights to be wired
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pipes[MAX_PIPES];
    int32_t pipe_count;
    id<MTLCommandBuffer> cmd;
    id<MTLComputeCommandEncoder> enc;
    id<MTLCommandBuffer> behind; // committed by mtl_cmd_commit_next and not waited for yet
    // PULI_PROFILE=1: every dispatch runs alone in its own command buffer and its GPU time is added per kernel.
    bool profile;
    int32_t cur_pipe;
    char *pipe_names[MAX_PIPES];
    double gpu_s[MAX_PIPES];
    uint64_t gpu_n[MAX_PIPES];
    double total_gpu_s;
} MtlCtx;

static void profile_split(MtlCtx *ctx);
static void stop_on_error(id<MTLCommandBuffer> cmd);

int64_t mtl_init(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "mtl_init: no Metal device\n");
            return 0;
        }
        MtlCtx *ctx = (MtlCtx *)calloc(1, sizeof(MtlCtx));
        ctx->device = dev;
        ctx->queue = [dev newCommandQueue];
        ctx->resident = [dev newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
        [ctx->queue addResidencySet:ctx->resident];
        ctx->profile = getenv("PULI_PROFILE") != NULL;
        return (int64_t)(uintptr_t)ctx;
    }
}

uint64_t mtl_device_name(int64_t ctx_h, uint8_t *out, size_t out_len) {
    @autoreleasepool {
        MtlCtx *ctx = (MtlCtx *)(uintptr_t)ctx_h;
        const char *name = [[ctx->device name] UTF8String];
        size_t n = strlen(name);
        if (n > out_len) n = out_len;
        memcpy(out, name, n);
        return (uint64_t)n;
    }
}

uint64_t mtl_allocated_bytes(int64_t ctx_h) {
    MtlCtx *ctx = (MtlCtx *)(uintptr_t)ctx_h;
    return (uint64_t)[ctx->device currentAllocatedSize];
}

// 1 when a read of stdin would not block.
int32_t mtl_stdin_ready(void) {
    struct pollfd p = {.fd = 0, .events = POLLIN};
    return poll(&p, 1, 0) > 0;
}

uint64_t mtl_time_ns(void) {
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
}

int32_t mtl_compile(int64_t ctx_h, const uint8_t *src, size_t len) {
    @autoreleasepool {
        MtlCtx *ctx = (MtlCtx *)(uintptr_t)ctx_h;
        NSString *s = [[NSString alloc] initWithBytes:src length:len encoding:NSUTF8StringEncoding];
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.mathMode = MTLMathModeFast;
        opts.languageVersion = MTLLanguageVersion4_0; // matmul2d
        NSError *err = nil;
        id<MTLLibrary> lib = [ctx->device newLibraryWithSource:s options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "mtl_compile error: %s\n", [[err localizedDescription] UTF8String]);
            return -1;
        }
        ctx->lib = lib;
        return 0;
    }
}

int32_t mtl_pipeline(int64_t ctx_h, const uint8_t *name, size_t len) {
    @autoreleasepool {
        MtlCtx *ctx = (MtlCtx *)(uintptr_t)ctx_h;
        if (!ctx->lib || ctx->pipe_count >= MAX_PIPES) return -1;
        NSString *ns = [[NSString alloc] initWithBytes:name length:len encoding:NSUTF8StringEncoding];
        id<MTLFunction> fn = [ctx->lib newFunctionWithName:ns];
        if (!fn) {
            fprintf(stderr, "mtl_pipeline: function not found: %.*s\n", (int)len, (const char *)name);
            return -2;
        }
        NSError *err = nil;
        id<MTLComputePipelineState> pso = [ctx->device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            fprintf(stderr, "mtl_pipeline error for %.*s: %s\n", (int)len, (const char *)name, [[err localizedDescription] UTF8String]);
            return -3;
        }
        int32_t id = ctx->pipe_count++;
        ctx->pipes[id] = pso;
        ctx->pipe_names[id] = strdup([ns UTF8String]);
        return id;
    }
}

int64_t mtl_buf_new(int64_t ctx_h, uint64_t nbytes) {
    @autoreleasepool {
        MtlCtx *ctx = (MtlCtx *)(uintptr_t)ctx_h;
        if (nbytes == 0) nbytes = 16;
        id<MTLBuffer> buf = [ctx->device newBufferWithLength:(NSUInteger)nbytes options:MTLResourceStorageModeShared];
        if (!buf) {
            fprintf(stderr, "mtl_buf_new failed for %llu bytes\n", (unsigned long long)nbytes);
            return 0;
        }
        [ctx->resident addAllocation:buf];
        return (int64_t)(uintptr_t)(__bridge_retained void *)buf;
    }
}

// Wire every buffer made so far. Call it after loading.
void mtl_make_resident(int64_t ctx_h) {
    MtlCtx *ctx = (MtlCtx *)(uintptr_t)ctx_h;
    [ctx->resident commit];
    [ctx->resident requestResidency];
}

void mtl_buf_free(int64_t ctx_h, int64_t buf_h) {
    if (!buf_h) return;
    @autoreleasepool {
        id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)(void *)(uintptr_t)buf_h;
        [((MtlCtx *)(uintptr_t)ctx_h)->resident removeAllocation:buf];
    }
}

void mtl_buf_write_u32(int64_t buf_h, uint64_t idx, uint32_t val) {
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)(void *)(uintptr_t)buf_h;
    ((uint32_t *)[buf contents])[idx] = val;
}

uint32_t mtl_buf_read_u32(int64_t buf_h, uint64_t idx) {
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)(void *)(uintptr_t)buf_h;
    return ((const uint32_t *)[buf contents])[idx];
}

int32_t mtl_file_open(const uint8_t *path, size_t len) {
    char *cpath = (char *)malloc(len + 1);
    memcpy(cpath, path, len);
    cpath[len] = '\0';
    int fd = open(cpath, O_RDONLY);
    free(cpath);
    return (int32_t)fd;
}

int32_t mtl_file_create(const uint8_t *path, size_t len) {
    char cpath[1024];
    if (len >= sizeof(cpath)) return -1;
    memcpy(cpath, path, len);
    cpath[len] = 0;
    return open(cpath, O_WRONLY | O_CREAT | O_TRUNC, 0600);
}

int64_t mtl_file_pwrite_buf(int32_t fd, uint64_t file_off, int64_t buf_h, uint64_t buf_off, uint64_t nbytes) {
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)(void *)(uintptr_t)buf_h;
    const uint8_t *src = (const uint8_t *)[buf contents] + buf_off;
    for (uint64_t done = 0; done < nbytes;) {
        ssize_t w = pwrite(fd, src + done, MIN(nbytes - done, 128ULL << 20), (off_t)(file_off + done));
        if (w <= 0) return -1;
        done += (uint64_t)w;
    }
    return (int64_t)nbytes;
}

// Set the file's modification time to now.
void mtl_file_touch(int32_t fd) {
    futimes(fd, NULL);
}

void mtl_file_close(int32_t fd) {
    if (fd >= 0) close(fd);
}

int64_t mtl_file_pread_to_buf(int32_t fd, uint64_t file_off, int64_t buf_h, uint64_t buf_off, uint64_t nbytes) {
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)(void *)(uintptr_t)buf_h;
    uint8_t *dst = (uint8_t *)[buf contents] + buf_off;
    uint64_t done = 0;
    while (done < nbytes) {
        size_t chunk = (nbytes - done) > (128ULL << 20) ? (128ULL << 20) : (size_t)(nbytes - done);
        ssize_t r = pread(fd, dst + done, chunk, (off_t)(file_off + done));
        if (r <= 0) return -1;
        done += (uint64_t)r;
    }
    return (int64_t)done;
}

int64_t mtl_file_pread_bytes(int32_t fd, uint64_t file_off, uint8_t *out, size_t len) {
    size_t done = 0;
    while (done < len) {
        ssize_t r = pread(fd, out + done, len - done, (off_t)(file_off + done));
        if (r <= 0) return -1;
        done += (size_t)r;
    }
    return (int64_t)done;
}

void mtl_cmd_begin(int64_t ctx_h) {
    @autoreleasepool {
        MtlCtx *ctx = (MtlCtx *)(uintptr_t)ctx_h;
        ctx->cmd = [ctx->queue commandBufferWithUnretainedReferences];
        ctx->enc = [ctx->cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    }
}

// Dispatches run concurrently until a barrier: call it before a dispatch that reads what an earlier one wrote.
void mtl_barrier(int64_t ctx_h) {
    MtlCtx *ctx = (MtlCtx *)(uintptr_t)ctx_h;
    [ctx->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void mtl_set_pipe(int64_t ctx_h, int32_t pid) {
    MtlCtx *ctx = (MtlCtx *)(uintptr_t)ctx_h;
    [ctx->enc setComputePipelineState:ctx->pipes[pid]];
    ctx->cur_pipe = pid;
}

void mtl_set_buf(int64_t ctx_h, uint32_t idx, int64_t buf_h, uint64_t offset) {
    MtlCtx *ctx = (MtlCtx *)(uintptr_t)ctx_h;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)(void *)(uintptr_t)buf_h;
    [ctx->enc setBuffer:buf offset:(NSUInteger)offset atIndex:(NSUInteger)idx];
}

void mtl_set_u32_4(int64_t ctx_h, uint32_t idx, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    MtlCtx *ctx = (MtlCtx *)(uintptr_t)ctx_h;
    uint32_t p[4] = {a, b, c, d};
    [ctx->enc setBytes:p length:sizeof(p) atIndex:(NSUInteger)idx];
}

void mtl_set_f32_4(int64_t ctx_h, uint32_t idx, float a, float b, float c, float d) {
    MtlCtx *ctx = (MtlCtx *)(uintptr_t)ctx_h;
    float p[4] = {a, b, c, d};
    [ctx->enc setBytes:p length:sizeof(p) atIndex:(NSUInteger)idx];
}

void mtl_dispatch_tg(int64_t ctx_h, uint32_t gx, uint32_t gy, uint32_t gz,
                     uint32_t tx, uint32_t ty, uint32_t tz) {
    MtlCtx *ctx = (MtlCtx *)(uintptr_t)ctx_h;
    [ctx->enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
             threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
    if (ctx->profile) profile_split(ctx);
}

void mtl_dispatch_threads(int64_t ctx_h, uint32_t gx, uint32_t gy, uint32_t gz,
                          uint32_t tx, uint32_t ty, uint32_t tz) {
    MtlCtx *ctx = (MtlCtx *)(uintptr_t)ctx_h;
    [ctx->enc dispatchThreads:MTLSizeMake(gx, gy, gz)
        threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
    if (ctx->profile) profile_split(ctx);
}

void mtl_cmd_commit_wait(int64_t ctx_h) {
    @autoreleasepool {
        MtlCtx *ctx = (MtlCtx *)(uintptr_t)ctx_h;
        [ctx->enc endEncoding];
        [ctx->cmd commit];
        [ctx->cmd waitUntilCompleted];
        stop_on_error(ctx->cmd);
        ctx->total_gpu_s += [ctx->cmd GPUEndTime] - [ctx->cmd GPUStartTime];
        ctx->enc = nil;
        ctx->cmd = nil;
    }
}

static void stop_on_error(id<MTLCommandBuffer> cmd) {
    if (![cmd error]) return;
    // Its buffers hold garbage now. Stop, so that no wrong reply is sent and nothing wrong is saved.
    fprintf(stderr, "GPU command failed: %s\n", [[[cmd error] localizedDescription] UTF8String]);
    exit(3);
}

// Commit, and wait only for the commit before this one: with two sets of input buffers the CPU fills one while the GPU reads the other.
void mtl_cmd_commit_next(int64_t ctx_h) {
    @autoreleasepool {
        MtlCtx *ctx = (MtlCtx *)(uintptr_t)ctx_h;
        [ctx->enc endEncoding];
        [ctx->cmd commit];
        if (ctx->behind) {
            [ctx->behind waitUntilCompleted];
            stop_on_error(ctx->behind);
        }
        ctx->behind = ctx->cmd;
        ctx->enc = nil;
        ctx->cmd = nil;
    }
}

static void profile_split(MtlCtx *ctx) {
    double before = ctx->total_gpu_s;
    mtl_cmd_commit_wait((int64_t)(uintptr_t)ctx);
    ctx->gpu_s[ctx->cur_pipe] += ctx->total_gpu_s - before;
    ctx->gpu_n[ctx->cur_pipe]++;
    mtl_cmd_begin((int64_t)(uintptr_t)ctx);
}

// GPU busy time of completed command buffers since the last profile report.
uint64_t mtl_gpu_ns(int64_t ctx_h) {
    return (uint64_t)(((MtlCtx *)(uintptr_t)ctx_h)->total_gpu_s * 1e9);
}

// Print GPU time since the last call under `label`, per kernel when profiling, then reset the counters.
void mtl_profile_report(int64_t ctx_h, const uint8_t *label, size_t len) {
    MtlCtx *ctx = (MtlCtx *)(uintptr_t)ctx_h;
    if (ctx->profile) {
        fprintf(stderr, "[profile] %.*s: gpu %.1f ms\n", (int)len, (const char *)label, ctx->total_gpu_s * 1e3);
        for (int i = 0; i < ctx->pipe_count; i++) {
            if (!ctx->gpu_n[i]) continue;
            fprintf(stderr, "[profile]   %-24s %6llu x %8.1f us = %9.1f ms  %5.1f%%\n", ctx->pipe_names[i],
                    ctx->gpu_n[i], ctx->gpu_s[i] / ctx->gpu_n[i] * 1e6, ctx->gpu_s[i] * 1e3, 100 * ctx->gpu_s[i] / ctx->total_gpu_s);
            ctx->gpu_s[i] = 0;
            ctx->gpu_n[i] = 0;
        }
    }
    ctx->total_gpu_s = 0;
}

