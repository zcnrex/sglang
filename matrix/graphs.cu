#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <vector>

static void check(CUresult r, int line) {
  if (r != CUDA_SUCCESS) {
    const char *s = nullptr;
    cuGetErrorString(r, &s);
    fprintf(stderr, "graphs.cu line %d CUDA error %d (%s)\n", line, r, s);
    abort();
  }
}
#define CHECK(x) check((x), __LINE__)

struct Capture {
  CUgraph graph;
  CUgraphNode node = nullptr;
  const char *name = nullptr;
};

struct Replay {
  CUgraphExec exec;
  CUmodule module = nullptr;
};

extern "C" void begin_capture(CUstream stream) {
  CHECK(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
}

extern "C" Capture *end_capture(CUstream stream) {
  auto *c = new Capture;
  CHECK(cuStreamEndCapture(stream, &c->graph));
  size_t count = 0;
  CHECK(cuGraphGetNodes(c->graph, nullptr, &count));
  std::vector<CUgraphNode> nodes(count);
  CHECK(cuGraphGetNodes(c->graph, nodes.data(), &count));
  for (auto n : nodes) {
    CUgraphNodeType type;
    CHECK(cuGraphNodeGetType(n, &type));
    if (type != CU_GRAPH_NODE_TYPE_KERNEL)
      continue;
    CUDA_KERNEL_NODE_PARAMS p{};
    CHECK(cuGraphKernelNodeGetParams(n, &p));
    const char *name;
    if (p.func)
      CHECK(cuFuncGetName(&name, p.func));
    else
      CHECK(cuKernelGetName(&name, p.kern));
    if (strstr(name, "fp8_fp4_mega_moe_impl")) {
      if (c->node)
        abort();
      c->node = n;
      c->name = name;
    }
  }
  if (!c->node) {
    fprintf(stderr, "No MegaMoE kernel found in %zu nodes\n", count);
    abort();
  }
  return c;
}

extern "C" const char *symbol(Capture *c) { return c->name; }

extern "C" Replay *make_replay(Capture *c, const char *path) {
  auto *r = new Replay;
  CUgraph copy;
  CHECK(cuGraphClone(&copy, c->graph));
  if (path) {
    CUgraphNode n;
    CHECK(cuGraphNodeFindInClone(&n, c->node, copy));
    CUDA_KERNEL_NODE_PARAMS p{};
    CHECK(cuGraphKernelNodeGetParams(n, &p));
    CHECK(cuModuleLoad(&r->module, path));
    CHECK(cuModuleGetFunction(&p.func, r->module, c->name));
    p.kern = nullptr;
    p.ctx = nullptr;
    CHECK(cuFuncSetAttribute(p.func,
                             CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                             p.sharedMemBytes));
    CHECK(cuGraphKernelNodeSetParams(n, &p));
  }
  CHECK(cuGraphInstantiateWithFlags(&r->exec, copy, 0));
  CHECK(cuGraphDestroy(copy));
  return r;
}

extern "C" void replay(Replay *r, CUstream stream) {
  CHECK(cuGraphLaunch(r->exec, stream));
}
extern "C" void release_replay(Replay *r) {
  CHECK(cuGraphExecDestroy(r->exec));
  if (r->module)
    CHECK(cuModuleUnload(r->module));
  delete r;
}
extern "C" void release_capture(Capture *c) {
  CHECK(cuGraphDestroy(c->graph));
  delete c;
}
