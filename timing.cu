#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <fstream>
#include <random>
#include <string>
#include <vector>

void check(CUresult status, int line) {
  if (status == CUDA_SUCCESS)
    return;
  const char *msg = "unknown";
  cuGetErrorString(status, &msg);
  std::fprintf(stderr, "line %d: %s\n", line, msg);
  std::exit(1);
}
#define CUDA(f) check((f), __LINE__)

using Functions = std::array<CUfunction, 5>;
struct Shape {
  int blocks, threads, iters;
};

void launch(CUfunction fn, Shape shape, CUdeviceptr out, CUdeviceptr in) {
  void *args[] = {&out, &in, &shape.iters};
  CUDA(cuLaunchKernel(fn, shape.blocks, 1, 1, shape.threads, 1, 1, 0, nullptr,
                      args, nullptr));
}

void run(const std::string &name, int width, const Functions &fn, Shape shape,
         std::mt19937 &rng, std::ofstream &log) {
  int lanes = shape.blocks * shape.threads;
  std::vector<float> input(lanes * (width + 3)), ref(lanes * width),
      actual(ref.size());
  CUdeviceptr in, out;
  CUDA(cuMemAlloc(&in, input.size() * sizeof(float)));
  CUDA(cuMemAlloc(&out, ref.size() * sizeof(float)));
  for (int iters : {1, 7, shape.iters}) {
    for (auto &v : input)
      v = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
    for (int i = 0; i < lanes; i++)
      input[i] *= 0.00003f;
    CUDA(cuMemcpyHtoD(in, input.data(), input.size() * sizeof(float)));
    for (int k = 0; k < 5; k++) {
      CUDA(cuMemsetD8(out, 255, ref.size() * sizeof(float)));
      launch(fn[k], {shape.blocks, shape.threads, iters}, out, in);
      CUDA(cuMemcpyDtoH(actual.data(), out, actual.size() * sizeof(float)));
      if (k == 0)
        ref = actual;
      for (size_t j = 0; j < ref.size(); ++j) {
        if (!std::isfinite(actual[j]) ||
            std::memcmp(&actual[j], &ref[j], sizeof(float))) {
          std::fprintf(
              stderr, "%s variant %d lanes %d iter %d mismatch %zu: %a vs %a\n",
              name.c_str(), k, lanes, iters, j, actual[j], ref[j]);
          std::exit(2);
        }
      }
    }
  }
  CUevent a, b;
  CUDA(cuEventCreate(&a, 0));
  CUDA(cuEventCreate(&b, 0));
  std::array<int, 5> order = {0, 1, 2, 3, 4};
  constexpr int launches = 5;
  for (int round = -5; round < 31; ++round) {
    std::shuffle(order.begin(), order.end(), rng);
    for (int k : order) {
      CUDA(cuEventRecord(a, nullptr));
      for (int j = 0; j < launches; ++j)
        launch(fn[k], shape, out, in);
      CUDA(cuEventRecord(b, nullptr));
      CUDA(cuEventSynchronize(b));
      float ms;
      CUDA(cuEventElapsedTime(&ms, a, b));
      if (round >= 0)
        log << name << "," << lanes << "," << shape.iters << "," << round << ","
            << k << "," << ms * 1000 / launches << "\n";
    }
  }
  CUDA(cuEventDestroy(a));
  CUDA(cuEventDestroy(b));
  CUDA(cuMemFree(in));
  CUDA(cuMemFree(out));
  log.flush();
  std::printf("%s %d threads bitwise OK\n", name.c_str(), lanes);
  std::fflush(stdout);
}

int main() {
  CUDA(cuInit(0));
  CUdevice dev;
  CUDA(cuDeviceGet(&dev, 0));
  int major, minor;
  CUDA(cuDeviceGetAttribute(&major,
                            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev));
  CUDA(cuDeviceGetAttribute(&minor,
                            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev));
  if (major != 10 || minor != 7)
    return 3;
  CUcontext ctx;
  CUDA(cuDevicePrimaryCtxRetain(&ctx, dev));
  CUDA(cuCtxSetCurrent(ctx));
  const char *seed = std::getenv("SEED");
  std::mt19937 rng(seed ? std::stoul(seed) : 901);
  std::ifstream tasks("manifest.txt");
  std::ofstream log("timings.csv");
  if (!tasks || !log)
    return 4;
  log << "case,lanes,iters,round,variant,us\n";
  int width;
  std::string name;
  while (tasks >> name >> width) {
    const std::string suffix[] = {".cubin", "-list.cubin", "-net.cubin",
                                  "-local.cubin", "-control.cubin"};
    std::array<CUmodule, 5> modules;
    Functions fn;
    for (int k = 0; k < 5; k++) {
      CUDA(cuModuleLoad(&modules[k], (name + suffix[k]).c_str()));
      CUDA(cuModuleGetFunction(&fn[k], modules[k], "work"));
    }
    run(name, width, fn, {1, 32, 1024}, rng, log);
    run(name, width, fn, {1024, 128, 128}, rng, log);
    for (auto mod : modules)
      CUDA(cuModuleUnload(mod));
  }
  CUDA(cuDevicePrimaryCtxRelease(dev));
}
