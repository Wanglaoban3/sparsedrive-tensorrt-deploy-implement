// sp_modelnode — M3/M4: 总线消费进程 = 前处理 + 引擎推理 + 时序状态闭环.
// 链路: acquire(shm 槽, fence 语义持引用) → P2 投影矩阵/host t_matrix(double)
// → M2 前处理 kernel(读 registered shm 设备指针) → 引擎 enqueue →
// next_* D2D 回写 prev_* → dump 19 路输出(与链路二 outv8 同名同布局).
// 场景边界口径与链路二一致: 只重置 t_matrix(identity)+dt(0.5), 实例状态
// 跨场景保留; 首帧零状态(f32=0/id=-1/count=0); time_interval=帧间 ts 差.
//
// M5 拆分链(--hd): 主引擎位换成 e_hd, 前面加 e_bb2 —— bb2 输出张量按名字
// 全等 D2D 直供 hd 输入(run_engine2 同款零拷贝, col_feats 按 parity 固定
// 双份); graph 按 bb2/hd×2 parity 捕两张(事件夹中间, 分段计时); 感知状态
// 反馈不变(全来自 hd, bb2 无状态).
// M6a 二级(--mp): e_mp 同进程第三级, 9 个感知输入按名字映射直绑 hd 输出
// 缓冲(零拷贝), t_matrix 直绑 d_tmat[p]; 9 张历史状态单缓冲外旋 D2D,
// 场景首帧全清零(与感知"只重置 tmat/dt"两套口径并存); mp 不捕 graph
// (M7 再议), 逐帧 setTensorAddress(parity 别名); 输出 dump 到 outm_XX.
//
// M4 双缓冲流水线(默认): 3 stream, 2 帧在飞 ——
//   pre_stream:  H2D 参数 + 前处理(帧 k)        ┐
//   eng_stream:  等前处理事件 → 推理 → 反馈 D2D  ├ 帧 k-1 推理与帧 k 前处理重叠
//   post_stream: 等推理事件 → 19 路 D2H(pinned) ┘
//   CPU 只在"帧 k-2 后处理完成"处同步; 槽位引用挂 ev_preB 事件由释放队列
//   异步归还(fence 语义不变, CPU 不等前处理); 输出/输入全按奇偶双份,
//   引擎写 out[p] 前先等 post 上次用完(parity p 的 D2H 完成).
//   --serial 退回 M3 串行模式; --graph 把"推理+反馈"按 parity 各捕获成
//   CUDA graph 反复 launch; --loop 允许帧数超过清单(清单序回绕, 稳定性压测).
//
// 用法: sp_modelnode <ring> <engine|bb2.engine> <plugin.so> <manifest.jsonl>
//                    <out_dir> [--hd hd.engine] [--mp mp.engine]
//                    [--frames N] [--warmup W] [--dump-img N]
//                    [--img-from <dir|file|tpl>] [--serial] [--graph]
//                    [--loop] [--no-dump] [--det-thr F] [--map-thr F]
//                    [--det-topk N] [--mailbox NAME]
// Q1-Q3: 每帧后处理完成后 det/map decode (口径=离线评测脚本, postproc.h),
// 结果发布到单槽 latest-wins 信箱 (sp_result.h, 默认 sp_result_<ring>),
// 并逐帧追加 JSON 旁路 out_dir/result.jsonl (--no-dump 时跳过 JSON 落盘).
#include <cuda_runtime.h>
#include <dirent.h>
#include <dlfcn.h>
#include <signal.h>
#include <sys/stat.h>
#include <time.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <NvInfer.h>

#include "postproc.h"
#include "preproc.h"
#include "sp_bus.h"
#include "sp_dmapool.h"
#include "sp_postproc.h"
#include "sp_result.h"
#include "sp_safety.h"
#include "sp_watch.h"

using namespace sp;

// sp_safety.cu (nvcc 编译, 链接期汇合)
namespace sp {
namespace saf {
void absmax_zero_async(int* dev_out, cudaStream_t s);
void absmax_async(const float* p, size_t n, int* dev_out, cudaStream_t s);
void inject_nan_async(float* p, int n, cudaStream_t s);
}  // namespace saf
}  // namespace sp

static volatile sig_atomic_t g_stop = 0;
static void on_sig(int) { g_stop = 1; }

// ---- Phase C 在线遥测 (spec §7 C1): 1Hz 采样线程 ----
// 温度/时钟: /sys/class/thermal (type 含 GPU/CPU 的第一个 zone, milli°C→°C)
// + /sys/class/devfreq/*ga10b*/cur_freq (Hz→MHz); 读不到 = -1 → 落盘 null/
// "n/a". 采样值缓存原子量供 frame_log 逐帧扩列 (主循环只做原子读, 不阻塞);
// 每秒一行 JSON(env+perf) 追加 <out_dir>/telemetry.jsonl, perf = watchdog
// 同一份 512 帧窗的 p50/p99, 逐行 fflush (fatal _exit 路径不丢已写行).
static std::atomic<int> g_gpu_temp{-1};
static std::atomic<int> g_cpu_temp{-1};
static std::atomic<int> g_clk_mhz{-1};

static int read_thermal_c(const char* key) {
  DIR* d = opendir("/sys/class/thermal");
  if (!d) return -1;
  int out = -1;
  struct dirent* e;
  while ((e = readdir(d))) {
    if (strncmp(e->d_name, "thermal_zone", 12)) continue;
    char p[160], ty[64] = "";
    snprintf(p, sizeof(p), "/sys/class/thermal/%s/type", e->d_name);
    FILE* f = fopen(p, "r");
    if (!f) continue;
    if (!fgets(ty, sizeof(ty), f)) {
      fclose(f);
      continue;
    }
    fclose(f);
    if (!strstr(ty, key)) continue;
    snprintf(p, sizeof(p), "/sys/class/thermal/%s/temp", e->d_name);
    f = fopen(p, "r");
    if (!f) break;
    int mc = -1;
    if (fscanf(f, "%d", &mc) == 1 && mc > 0) out = mc / 1000;
    fclose(f);
    break;  // type 匹配的第一个 zone
  }
  closedir(d);
  return out;
}

static int read_gpu_clk_mhz() {
  DIR* d = opendir("/sys/class/devfreq");
  if (!d) return -1;
  int out = -1;
  struct dirent* e;
  while ((e = readdir(d))) {
    if (!strstr(e->d_name, "ga10b")) continue;  // Orin iGPU devfreq
    char p[192];
    snprintf(p, sizeof(p), "/sys/class/devfreq/%s/cur_freq", e->d_name);
    FILE* f = fopen(p, "r");
    if (!f) break;
    long hz = 0;
    if (fscanf(f, "%ld", &hz) == 1 && hz > 0) out = (int)(hz / 1000000);
    fclose(f);
    break;
  }
  closedir(d);
  return out;
}

static void telemetry_start(const char* out_dir) {
  char path[512];
  snprintf(path, sizeof(path), "%s/telemetry.jsonl", out_dir);
  FILE* f = fopen(path, "a");
  std::thread([f]() {
    auto jn = [](char* b, size_t n, int v) {
      if (v < 0) snprintf(b, n, "null");
      else snprintf(b, n, "%d", v);
    };
    while (!g_stop) {
      struct timespec ts = {1, 0};
      nanosleep(&ts, nullptr);
      if (g_stop) break;
      int gt = read_thermal_c("GPU"), ct = read_thermal_c("CPU");
      int ck = read_gpu_clk_mhz();
      g_gpu_temp.store(gt);
      g_cpu_temp.store(ct);
      g_clk_mhz.store(ck);
      if (!f) continue;
      char a1[16], a2[16], a3[16];
      jn(a1, sizeof(a1), gt);
      jn(a2, sizeof(a2), ct);
      jn(a3, sizeof(a3), ck);
      fprintf(f,
              "{\"t\":%lld,\"type\":\"tick\",\"seq\":%lu,"
              "\"gpu_temp_c\":%s,\"cpu_temp_c\":%s,\"sm_clock_mhz\":%s,"
              "\"pre_p50\":%.2f,\"pre_p99\":%.2f,"
              "\"bb2_p50\":%.2f,\"bb2_p99\":%.2f,"
              "\"hd_p50\":%.2f,\"hd_p99\":%.2f,"
              "\"mp_p50\":%.2f,\"mp_p99\":%.2f,"
              "\"post_p50\":%.2f,\"post_p99\":%.2f}\n",
              (long long)(now_real_ns() / 1000000000LL),
              (unsigned long)watch_seq_get(), a1, a2, a3, watch_p50(kWsPre),
              watch_p99(kWsPre), watch_p50(kWsBB2), watch_p99(kWsBB2),
              watch_p50(kWsHD), watch_p99(kWsHD), watch_p50(kWsMP),
              watch_p99(kWsMP), watch_p50(kWsPost), watch_p99(kWsPost));
      fflush(f);
    }
  }).detach();
}

class Logger : public nvinfer1::ILogger {
  void log(Severity s, const char* msg) noexcept override {
    if (s <= Severity::kWARNING) printf("[TRT] %s\n", msg);
  }
};

// ---------- 极简 manifest v2 解析 ----------
struct FrameMetaV2 {
  uint64_t ts_ns;
  uint32_t scene;
  std::string cam_path[6];
  double l2i[6][16];
  double l2g[16];
};

struct ManifestV2 {
  PreprocParams pp;
  double resize = 0.0;  // aug resize (P2 用)
  std::vector<FrameMetaV2> frames;
};

static bool scan_nums_after(const std::string& s, size_t from,
                            const char* key, double* out, int n) {
  std::string pat = "\"" + std::string(key) + "\"";
  size_t p = s.find(pat, from);
  if (p == std::string::npos) return false;
  int got = 0;
  bool in_str = false;
  while (p < s.size() && got < n) {
    char ch = s[p];
    if (ch == '"') in_str = !in_str;
    if (!in_str && ((ch >= '0' && ch <= '9') || ch == '-' || ch == '+' ||
                    ch == '.' || ch == 'e' || ch == 'E')) {
      char* end = nullptr;
      out[got++] = strtod(s.c_str() + p, &end);
      p = end - s.c_str();
      continue;
    }
    ++p;
  }
  return got == n;
}

static bool scan_u64_after(const std::string& s, size_t from,
                           const char* key, uint64_t* out) {
  std::string pat = "\"" + std::string(key) + "\"";
  size_t p = s.find(pat, from);
  if (p == std::string::npos) return false;
  p = s.find(':', p + pat.size());
  if (p == std::string::npos) return false;
  ++p;
  while (p < s.size() && (s[p] == ' ')) ++p;
  uint64_t v = 0;
  if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
  while (p < s.size() && s[p] >= '0' && s[p] <= '9')
    v = v * 10 + (uint64_t)(s[p++] - '0');
  *out = v;
  return true;
}

static bool load_manifest_v2(const char* path, ManifestV2* m) {
  FILE* f = fopen(path, "rb");
  if (!f) return false;
  char line[65536];
  if (!fgets(line, sizeof(line), f)) { fclose(f); return false; }
  std::string header(line);
  double hw[2], crop[4], mean[3], stdv[3], resize[1];
  if (!scan_nums_after(header, 0, "w", hw, 2) ||
      !scan_nums_after(header, 0, "resize", resize, 1) ||
      !scan_nums_after(header, 0, "crop", crop, 4) ||
      !scan_nums_after(header, 0, "mean", mean, 3) ||
      !scan_nums_after(header, 0, "std", stdv, 3)) {
    fclose(f);
    return false;
  }
  m->pp.src_w = (uint32_t)hw[0];
  m->pp.src_h = (uint32_t)hw[1];
  m->pp.resized_w = (uint32_t)crop[2];
  m->pp.resized_h = (uint32_t)crop[3];
  m->pp.out_w = m->pp.resized_w - (uint32_t)crop[0];
  m->pp.out_h = m->pp.resized_h - (uint32_t)crop[1];
  m->pp.crop_x = (uint32_t)crop[0];
  m->pp.crop_y = (uint32_t)crop[1];
  for (int i = 0; i < 3; ++i) {
    m->pp.mean[i] = (float)mean[i];
    m->pp.std[i] = (float)stdv[i];
  }
  m->resize = resize[0];
  int lineno = 0;
  while (fgets(line, sizeof(line), f)) {
    lineno += 1;
    std::string s(line);
    if (s.size() < 3) continue;
    FrameMetaV2 fm;
    memset(&fm, 0, sizeof(fm));
    if (!scan_u64_after(s, 0, "ts_ns", &fm.ts_ns)) { fclose(f); return false; }
    double sc;
    if (!scan_nums_after(s, 0, "scene", &sc, 1)) { fclose(f); return false; }
    fm.scene = (uint32_t)sc;
    std::string pat = "\"cams\"";
    size_t p = s.find(pat);
    size_t at = s.find('[', p);
    for (int c = 0; c < 6; ++c) {
      size_t q0 = s.find('"', at);
      size_t q1 = s.find('"', q0 + 1);
      fm.cam_path[c] = s.substr(q0 + 1, q1 - q0 - 1);
      at = q1 + 1;
    }
    if (!scan_nums_after(s, 0, "l2i", &fm.l2i[0][0], 96)) {
      fclose(f);
      return false;
    }
    if (!scan_nums_after(s, 0, "l2g", &fm.l2g[0], 16)) {
      fclose(f);
      return false;
    }
    m->frames.push_back(fm);
  }
  fclose(f);
  return true;
}

// ---------- host 4x4 (double, row-major) ----------
static void mat4_mul(const double* a, const double* b, double* o) {
  for (int r = 0; r < 4; ++r)
    for (int c = 0; c < 4; ++c) {
      double v = 0;
      for (int k = 0; k < 4; ++k) v += a[r * 4 + k] * b[k * 4 + c];
      o[r * 4 + c] = v;
    }
}

// 行主序 4x4 求逆 —— 刚体变换口径 ([R t; 0 1], l2g 由四元数构造, R 正交):
// inv = [R^T  -R^T t; 0 1], 平移在【列 3】(扁平下标 3/7/11), 行 3 恒 [0 0 0 1].
// 本项目两度踩坑, 都在这 16 个下标上: 先是抄 MESA gluInvertMatrix(列主序约定)
// 且抄错 inv[9]/inv[13]/inv[14], l2g 每帧 Z 平移差 -1.55m, det mAP -10pt;
// 后是解析式把 -R^T t 误写进行 3 (下标 12/13/14), tmat 底行爆炸到 1.5e6.
// numpy 二维下标验证过≠C 一维扁平下标写对, 必须按扁平下标复算. 2026-10-04 定案.
static bool mat4_inv(const double* m, double* o) {
  double tx = m[3], ty = m[7], tz = m[11];
  o[0] = m[0];
  o[1] = m[4];
  o[2] = m[8];
  o[3] = -(m[0] * tx + m[4] * ty + m[8] * tz);
  o[4] = m[1];
  o[5] = m[5];
  o[6] = m[9];
  o[7] = -(m[1] * tx + m[5] * ty + m[9] * tz);
  o[8] = m[2];
  o[9] = m[6];
  o[10] = m[10];
  o[11] = -(m[2] * tx + m[6] * ty + m[10] * tz);
  o[12] = 0;
  o[13] = 0;
  o[14] = 0;
  o[15] = 1.0;
  return true;
}

// P2: ida(参数化 scale/crop) @ lidar2img, double → f32
static void make_projection(const ManifestV2& man, int frame_idx,
                            float* out /*6*16 f32*/) {
  double ext[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  ext[0] = ext[5] = man.resize;  // aug resize (来自 manifest header)
  ext[2] = -(double)man.pp.crop_x;
  ext[6] = -(double)man.pp.crop_y;
  const FrameMetaV2& fm = man.frames[frame_idx];
  for (int c = 0; c < 6; ++c) {
    double tmp[16];
    mat4_mul(ext, &fm.l2i[c][0], tmp);
    for (int i = 0; i < 16; ++i) out[c * 16 + i] = (float)tmp[i];
  }
}

static double now_ns() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}

static uint64_t fnv1a(const std::string& s) {
  uint64_t h = 1469598103934665603ull;
  for (unsigned char c : s) {
    h ^= c;
    h *= 1099511628211ull;
  }
  return h;
}

static double pct(std::vector<double>& v, double q) {
  if (v.empty()) return 0;
  size_t i = (size_t)(q * (v.size() - 1) + 0.5);
  std::vector<double> s = v;
  std::sort(s.begin(), s.end());
  return s[std::min(i, s.size() - 1)];
}

// B2: 工件指纹 —— md5sum(coreutils) 经 popen, 仅 init 期调用.
static std::string md5sum_file(const char* path) {
  char cmd[640];
  snprintf(cmd, sizeof(cmd), "md5sum -b '%s' 2>/dev/null", path);
  FILE* f = popen(cmd, "r");
  if (!f) return "";
  char buf[160] = {0};
  size_t n = fread(buf, 1, sizeof(buf) - 1, f);
  pclose(f);
  if (!n) return "";
  char* sp = strchr(buf, ' ');
  if (sp) *sp = 0;
  return std::string(buf);
}

enum { kPar = 2 };  // 流水线深度 = 缓冲奇偶份数

struct Bind {
  std::string name;
  void* dev[kPar] = {nullptr, nullptr};
  size_t bytes = 0;
  bool is_input = false;
  bool alias = false;  // M5: bb2 输出别名到 hd 输入缓冲 (不分配不落盘)
  nvinfer1::DataType dt;
  char* host[kPar] = {nullptr, nullptr};  // pinned, 输出用
};

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  if (argc < 6) {
    fprintf(stderr,
            "usage: %s <ring> <engine|bb2.engine> <plugin> <manifest.jsonl> "
            "<out_dir> [--hd hd.engine] [--mp mp.engine] [--frames N] "
            "[--warmup W] [--dump-img N] [--img-from P] [--serial] [--graph] "
            "[--dual] [--loop] [--no-dump] [--det-thr F] [--map-thr F] "
            "[--det-topk N] [--mailbox NAME] [--cmd N] [--dma] "
            "[--postproc-cpu] [--parity] "
            "[--selftest] [--selftest-dump DIR] [--golden DIR]\n",
            argv[0]);
    return 2;
  }
  const char* ring = argv[1];
  // Phase D 日志兜底: 镜像无 logrotate 时防 /var/log 写满盘 — 启动时
  // >100MB 截断 (systemd append 句柄 O_APPEND, 截断后写回新 EOF, 安全)
  {
    std::string lp = std::string("/var/log/sp/node-") + ring + ".log";
    struct stat st;
    if (::stat(lp.c_str(), &st) == 0 && st.st_size > 100LL * 1024 * 1024)
      ::truncate(lp.c_str(), 0);
  }
  const char* engine_path = argv[2];
  const char* plugin_so = argv[3];
  const char* manifest_path = argv[4];
  std::string out_dir = argv[5];
  const char* hd_path = nullptr;   // M5: 拆分链 hd 引擎 (给定则 argv[2]=bb2)
  const char* mp_path = nullptr;   // M6a: e_mp 二级引擎
  long n_frames = -1;
  int warmup = 0;
  int dump_img_n = 0;   // 前 N 帧落盘实际喂给引擎的 img (对质用)
  const char* img_from = nullptr;  // 隔离模式: 目录根/模板/单文件
  bool serial = false, use_graph = false, loop = false, no_dump = false;
  bool skip_lag = false;  // M10: 生产跳序 (seq gap/环重置 → 跳到最新, 不 FATAL 12)
  bool dual = false;  // M7a: bb2 独立流与 hd+mp 重叠
  bool use_dma = false;  // M8: 采集源走设备池 (fd 导入), 绕开 mapped-shm 读
  bool pp_cpu = false;    // Step2: 后处理回退 CPU (默认 GPU, CUB sort 进 graph)
  bool pp_parity = false;  // Step2 门禁: 每帧 GPU/CPU 双跑对拍, 打 PPAR 行
  float det_thr = 0.0f, map_thr = 0.0f;  // Q2: 默认=离线评测口径(全保留)
  int det_topk = 300;
  int plan_cmd = 2;  // M6b: final_plan 便捷解码的 cmd (2=直行; 真 cmd 车辆给)
  std::string mailbox_name;
  bool use_selftest = false;      // B2: 开机自检 (金标容差 + 指纹)
  const char* selftest_dump = nullptr;  // B2 工具模式: 帧0张量落盘 (金标生成)
  std::string golden_dir;               // B2: 金标目录 (默认 golden/<ring>)
  for (int i = 6; i < argc; ++i) {
    if (!strcmp(argv[i], "--frames") && i + 1 < argc) n_frames = atol(argv[++i]);
    else if (!strcmp(argv[i], "--warmup") && i + 1 < argc) warmup = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--hd") && i + 1 < argc) hd_path = argv[++i];
    else if (!strcmp(argv[i], "--mp") && i + 1 < argc) mp_path = argv[++i];
    else if (!strcmp(argv[i], "--dump-img") && i + 1 < argc)
      dump_img_n = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--img-from") && i + 1 < argc)
      img_from = argv[++i];
    else if (!strcmp(argv[i], "--serial")) serial = true;
    else if (!strcmp(argv[i], "--dual")) dual = true;
    else if (!strcmp(argv[i], "--dma")) use_dma = true;
    else if (!strcmp(argv[i], "--postproc-cpu")) pp_cpu = true;
    else if (!strcmp(argv[i], "--parity")) pp_parity = true;
    else if (!strcmp(argv[i], "--graph")) use_graph = true;
    else if (!strcmp(argv[i], "--loop")) loop = true;
    else if (!strcmp(argv[i], "--no-dump")) no_dump = true;
    else if (!strcmp(argv[i], "--skip-lag")) skip_lag = true;
    else if (!strcmp(argv[i], "--selftest")) use_selftest = true;
    else if (!strcmp(argv[i], "--selftest-dump") && i + 1 < argc)
      selftest_dump = argv[++i];
    else if (!strcmp(argv[i], "--golden") && i + 1 < argc)
      golden_dir = argv[++i];
    else if (!strcmp(argv[i], "--det-thr") && i + 1 < argc)
      det_thr = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--map-thr") && i + 1 < argc)
      map_thr = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--det-topk") && i + 1 < argc)
      det_topk = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--cmd") && i + 1 < argc)
      plan_cmd = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--mailbox") && i + 1 < argc)
      mailbox_name = argv[++i];
  }
  if (mailbox_name.empty()) mailbox_name = std::string("sp_result_") + ring;
  if (golden_dir.empty())
    golden_dir = std::string("/opt/m0/trt-dev/golden/") + ring;
  if (det_topk > res::kDetCap) det_topk = res::kDetCap;
  if (dual && serial) {
    printf("modelnode: --dual 与 --serial 互斥, 退回串行\n");
    dual = false;
  }
  if (dual && !hd_path) {
    printf("modelnode: --dual 需要 --hd 拆分链, 忽略\n");
    dual = false;
  }
  signal(SIGINT, on_sig);
  signal(SIGTERM, on_sig);

  ManifestV2 man;
  if (!load_manifest_v2(manifest_path, &man)) {
    fatal_exit(10, "init", "bad manifest %s", manifest_path);
  }
  printf("modelnode: manifest %zu frames, %ux%u -> %ux%u\n",
         man.frames.size(), man.pp.src_w, man.pp.src_h, man.pp.out_w,
         man.pp.out_h);
  const long nman = (long)man.frames.size();
  if (!loop && (n_frames < 0 || n_frames > nman)) n_frames = nman;
  if (n_frames < 0) n_frames = nman;
  printf("modelnode: mode=%s%s%s run=%ld frames\n", serial ? "serial" : "pipe",
         use_graph ? "+graph" : "", dual ? "+dual" : "", n_frames);

  // ---- bus attach (consumer, CUDA Mapped 注册; 等发布端建环) ----
  char err[256];
  Bus* bus = nullptr;
  for (int t = 0; t < 240 && !bus; ++t) {
    bus = Bus::open(ring, man.pp.src_w, man.pp.src_h, false, false, err,
                    sizeof(err));
    if (bus) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(500));
  }
  if (!bus) {
    fatal_exit(10, "init", "bus open: %s", err);
  }
  const RingMeta* rm = bus->meta();
  cudaError_t ce = cudaHostRegister(bus->base(), bus->mapped_bytes(),
                                    cudaHostRegisterMapped);
  if (ce != cudaSuccess) {
    fatal_exit(12, "init", "register: %s", cudaGetErrorString(ce));
  }
  uint8_t* dev_base = nullptr;
  ce = cudaHostGetDevicePointer((void**)&dev_base, bus->base(), 0);
  if (ce != cudaSuccess) {
    fatal_exit(12, "init", "getdevptr: %s", cudaGetErrorString(ce));
  }
  printf("modelnode: registered %zu bytes, dev=%p\n", bus->mapped_bytes(),
         (void*)dev_base);

  // ---- M8: --dma 设备池导入 (fd 旁路, 消费端 cudaExternalMemory) ----
  const uint8_t* dma_dev[kRingDepth] = {};
  if (use_dma || rm->dma_present) {
    if (!rm->dma_present || !rm->dma_slot_bytes) {
      fatal_exit(10, "init", "--dma 但发布端未注册设备池");
    }
    if (!use_dma) {
      fatal_exit(10, "init", "发布端为 --dma 池 (shm payload 空), 节点必须加 --dma");
    }
    DmaPoolInfo want = {};
    want.magic = 0x53445031;  // "SDP1" (sp_dmapool.h)
    want.n_slots = rm->dma_n_slots;
    want.slot_bytes = rm->dma_slot_bytes;
    want.width = rm->width;
    want.height = rm->height;
    DmaPoolSub* sub = new DmaPoolSub();
    if (!sub->attach(ring, want, err, sizeof(err))) {
      fatal_exit(10, "init", "dma attach: %s", err);
    }
    if (want.n_slots > kRingDepth) {
      fatal_exit(10, "init", "dma slots %u > ring depth", want.n_slots);
    }
    for (uint32_t i = 0; i < want.n_slots; ++i)
      dma_dev[i] = sub->dev(i);
  }

  // ---- preproc ----
  Preproc pre;
  if (!pre.init(man.pp, err, sizeof(err))) {
    fatal_exit(12, "init", "preproc: %s", err);
  }
  cudaStream_t pre_stream, eng_stream, post_stream;
  cudaStream_t eng_streamB = nullptr;  // M7a: bb2 专用流 (--dual)
  cudaStreamCreate(&pre_stream);
  cudaStreamCreate(&eng_stream);
  cudaStreamCreate(&post_stream);
  const char* os_flag = getenv("SP_ONE_STREAM");
  if (os_flag && atoi(os_flag)) {
    eng_stream = pre_stream;  // 排查用: 前处理与引擎同流
    printf("modelnode: ONE-STREAM mode\n");
    if (dual) {
      printf("modelnode: SP_ONE_STREAM 与 --dual 冲突, 退回单流\n");
      dual = false;
    }
  }
  if (dual) cudaStreamCreate(&eng_streamB);

  // 双缓冲: img/参数按奇偶各 kPar 份; H2D 源用 pinned 暂存
  // (异步 H2D 不能读栈上临时值 —— 提交后 CPU 立即返回, 栈会失效)
  float* d_img[kPar];
  float* d_proj[kPar];
  float* d_tmat[kPar];
  float* d_dt[kPar];
  float* h_proj[kPar];
  float* h_tmat[kPar];
  float* h_dt[kPar];
  for (int p = 0; p < kPar; ++p) {
    cudaMalloc(&d_img[p], pre.out_bytes());
    cudaMalloc(&d_proj[p], 6 * 16 * 4);
    cudaMalloc(&d_tmat[p], 16 * 4);
    cudaMalloc(&d_dt[p], 4);
    cudaMallocHost(&h_proj[p], 6 * 16 * 4);
    cudaMallocHost(&h_tmat[p], 16 * 4);
    cudaMallocHost(&h_dt[p], 4);
  }

  // ---- engine: 双 context 按奇偶固定绑定 (无逐帧重绑) ----
  // M5: --hd 时 argv[2]=e_bb2, 主引擎位换成 e_hd; bb2 输出按名字全等
  // D2D 直供 hd 输入 (run_engine2 同款), 边界缓冲按 parity 双份固定.
  const bool use_hd = hd_path != nullptr;
  const char* main_path = use_hd ? hd_path : engine_path;
  void* plug = dlopen(plugin_so, RTLD_NOW);
  if (!plug) {
    fatal_exit(11, "init", "dlopen(%s): %s", plugin_so, dlerror());
  }
  printf("modelnode: plugin %s\n", plugin_so);
  Logger logger;
  auto rt = std::unique_ptr<nvinfer1::IRuntime>(
      nvinfer1::createInferRuntime(logger));
  auto load_eng = [&](const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) fatal_exit(11, "init", "open engine %s failed", path);
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<char> blob(sz);
    if (fread(blob.data(), 1, sz, f) != (size_t)sz)
      fatal_exit(11, "init", "short read engine %s", path);
    fclose(f);
    return std::unique_ptr<nvinfer1::ICudaEngine>(
        rt->deserializeCudaEngine(blob.data(), sz));
  };

  // -- bb2 侧 (拆分模式): img→col_feats, 输出别名到 hd 输入缓冲 --
  std::unique_ptr<nvinfer1::ICudaEngine> engineBB;
  nvinfer1::IExecutionContext* ctxBB[kPar] = {nullptr, nullptr};
  std::vector<Bind> bindsBB;
  std::string bb_out_name;
  if (use_hd) {
    engineBB = load_eng(engine_path);
    if (!engineBB) fatal_exit(11, "init", "bb2 deserialize FAILED");
    for (int p = 0; p < kPar; ++p) ctxBB[p] = engineBB->createExecutionContext();
    if (!ctxBB[0] || !ctxBB[1]) {
      fatal_exit(11, "init", "bb2 createExecutionContext FAILED");
    }
    int nbB = engineBB->getNbIOTensors();
    bindsBB.resize(nbB);
    int n_out = 0;
    for (int i = 0; i < nbB; ++i) {
      const char* name = engineBB->getIOTensorName(i);
      Bind& b = bindsBB[i];
      b.name = name;
      b.dt = engineBB->getTensorDataType(name);
      b.is_input = engineBB->getTensorIOMode(name) ==
                   nvinfer1::TensorIOMode::kINPUT;
      size_t vol = 1;
      auto dims = engineBB->getTensorShape(name);
      for (int d = 0; d < dims.nbDims; ++d) vol *= (size_t)dims.d[d];
      size_t es = b.dt == nvinfer1::DataType::kHALF
                      ? 2
                      : (b.dt == nvinfer1::DataType::kINT8 ? 1 : 4);
      b.bytes = vol * es;
      if (b.is_input) {
        // bb2 输入只应有 img (projection_mat 若在 bb2 侧也共享同一缓冲)
        if (!strcmp(name, "img")) {
          for (int p = 0; p < kPar; ++p) b.dev[p] = d_img[p];
        } else if (!strcmp(name, "projection_mat")) {
          for (int p = 0; p < kPar; ++p) b.dev[p] = d_proj[p];
        } else {
          fatal_exit(11, "init", "bb2 unexpected input %s", name);
        }
      } else {
        bb_out_name = name;
        n_out++;
        b.alias = true;  // 缓冲在 hd 侧分配后回填
      }
    }
    if (n_out != 1) {
      fatal_exit(11, "init", "bb2 outputs=%d (期望 1)", n_out);
    }
    printf("modelnode: bb2 %d tensors, boundary out %s\n", nbB,
           bb_out_name.c_str());
  }

  auto engine = load_eng(main_path);
  if (!engine) fatal_exit(11, "init", "deserialize FAILED %s", main_path);
  nvinfer1::IExecutionContext* ctx[kPar] = {nullptr, nullptr};
  for (int p = 0; p < kPar; ++p) ctx[p] = engine->createExecutionContext();
  if (!ctx[0] || !ctx[1]) {
    fatal_exit(11, "init", "createExecutionContext FAILED");
  }

  const int nb = engine->getNbIOTensors();
  std::vector<Bind> binds(nb);
  struct StateBind { Bind* in; Bind* out; };
  std::vector<StateBind> states;  // next_* → prev_* 反馈对
  for (int i = 0; i < nb; ++i) {
    const char* name = engine->getIOTensorName(i);
    Bind& b = binds[i];
    b.name = name;
    b.dt = engine->getTensorDataType(name);
    b.is_input = engine->getTensorIOMode(name) ==
                 nvinfer1::TensorIOMode::kINPUT;
    size_t vol = 1;
    auto dims = engine->getTensorShape(name);
    for (int d = 0; d < dims.nbDims; ++d) vol *= (size_t)dims.d[d];
    size_t es = b.dt == nvinfer1::DataType::kHALF
                    ? 2
                    : (b.dt == nvinfer1::DataType::kINT8 ? 1 : 4);
    b.bytes = vol * es;
    if (b.is_input) {
      if (!strcmp(name, "img")) {
        for (int p = 0; p < kPar; ++p) b.dev[p] = d_img[p];
      } else if (!strcmp(name, "projection_mat")) {
        if (b.bytes != 6 * 16 * 4) fatal_exit(11, "init", "proj size %zu", b.bytes);
        for (int p = 0; p < kPar; ++p) b.dev[p] = d_proj[p];
      } else if (!strcmp(name, "instance_t_matrix")) {
        if (b.bytes != 16 * 4) fatal_exit(11, "init", "tmat size %zu", b.bytes);
        for (int p = 0; p < kPar; ++p) b.dev[p] = d_tmat[p];
      } else if (!strcmp(name, "time_interval")) {
        if (b.bytes != 4) fatal_exit(11, "init", "dt size %zu", b.bytes);
        for (int p = 0; p < kPar; ++p) b.dev[p] = d_dt[p];
      } else if (use_hd && b.name == bb_out_name) {
        // M5 边界张量: 按 parity 固定双份 (graph 地址要求), bb2 输出直写
        for (int p = 0; p < kPar; ++p) {
          ce = cudaMalloc(&b.dev[p], b.bytes);
          if (ce != cudaSuccess) {
            fatal_exit(12, "init", "boundary malloc: %s",
                       cudaGetErrorString(ce));
          }
        }
        printf("modelnode: boundary %s (%zu B x%d, D2D 直供)\n", name,
               b.bytes, kPar);
      } else {
        // 时序状态: 单份 (推理全在 eng_stream 上定序, 反馈后下一帧才读)
        cudaMalloc(&b.dev[0], b.bytes);
        b.dev[1] = b.dev[0];
        states.push_back({&b, nullptr});
      }
    } else {
      for (int p = 0; p < kPar; ++p) {
        cudaMalloc(&b.dev[p], b.bytes);
        cudaMallocHost(&b.host[p], b.bytes);
      }
    }
  }
  if (use_hd) {
    // 边界回填: bb2 输出 dev = hd 输入 dev; bb2 ctx 绑定
    Bind* bb_out = nullptr;
    for (auto& b : bindsBB)
      if (!b.is_input) bb_out = &b;
    Bind* bnd = nullptr;
    for (auto& b : binds)
      if (b.is_input && b.name == bb_out_name) bnd = &b;
    if (!bb_out || !bnd) fatal_exit(11, "init", "boundary wire fail");
    if (bb_out->bytes != bnd->bytes || bb_out->dt != bnd->dt) {
      fatal_exit(11, "init", "boundary mismatch bb %zuB/%d vs hd %zuB/%d",
                 bb_out->bytes, (int)bb_out->dt, bnd->bytes, (int)bnd->dt);
    }
    for (int p = 0; p < kPar; ++p) bb_out->dev[p] = bnd->dev[p];
    for (int p = 0; p < kPar; ++p)
      for (auto& b : bindsBB)
        if (!ctxBB[p]->setTensorAddress(b.name.c_str(), b.dev[p])) {
          fatal_exit(11, "init", "bb2 setTensorAddress %s ctx%d failed",
                     b.name.c_str(), p);
        }
  }
  for (int p = 0; p < kPar; ++p)
    for (auto& b : binds)
      if (!ctx[p]->setTensorAddress(b.name.c_str(), b.dev[p])) {
        fatal_exit(11, "init", "setTensorAddress %s ctx%d failed",
                   b.name.c_str(), p);
      }
  printf("modelnode: %d tensors bound x%d ctx (%s)\n", nb, kPar,
         use_hd ? "split bb2+hd" : "single");
  // 反馈对: prev_x 输入 ↔ next_x 输出; 特例 prev_det_id ↔ next_det_instance_id
  for (auto& st : states) {
    std::string next = "next_" + st.in->name.substr(5);
    if (st.in->name == "prev_det_id") next = "next_det_instance_id";
    for (auto& b : binds)
      if (!b.is_input && b.name == next) st.out = &b;
    if (!st.out) fatal_exit(11, "init", "no output %s", next.c_str());
  }
  // 状态零填 (首帧): f32 → 0; i32 → -1 (id) / 0 (count).
  // 同时留设备侧复位模板 d_rst —— B1 探测器单帧异常时整体复位回该模板
  // (与 mp 侧 d_mrst 同一机制, "复用 k=0/40 零状态口径").
  std::vector<void*> d_rst;  // hd 状态复位模板, 与 states 一一对应
  for (auto& st : states) {
    bool is_id = st.in->name == "prev_det_id";  // 链路二零状态: id 全 -1
    bool is_cnt = st.in->name == "prev_id_count";
    std::vector<char> z(st.in->bytes);
    if (is_id) {
      int* p = (int*)z.data();
      for (size_t i = 0; i < st.in->bytes / 4; ++i) p[i] = -1;
    } else if (!is_cnt) {
      memset(z.data(), 0, z.size());
    }
    cudaMemcpy(st.in->dev[0], z.data(), st.in->bytes, cudaMemcpyHostToDevice);
    void* rst = nullptr;
    cudaMalloc(&rst, st.in->bytes);
    cudaMemcpy(rst, z.data(), st.in->bytes, cudaMemcpyHostToDevice);
    d_rst.push_back(rst);
    if (is_id)
      printf("modelnode: zero state %s -> all -1 (%zu B)\n",
             st.in->name.c_str(), st.in->bytes);
  }

  std::vector<Bind*> outs;
  for (auto& b : binds)
    if (!b.is_input) outs.push_back(&b);

  // ---- M6a: e_mp 二级引擎 (--mp) ----
  // 9 个感知输入按名字映射直绑感知输出缓冲(零拷贝, parity 别名), t_matrix
  // 直绑 d_tmat[p]; 9 张历史状态单缓冲外旋, 场景首帧全清零(模板 D2D);
  // mp 不捕 graph(M7 再议), 逐帧 setTensorAddress; 输出落 outm_XX.
  std::unique_ptr<nvinfer1::ICudaEngine> engineM;
  nvinfer1::IExecutionContext* ctxM = nullptr;
  std::vector<Bind> bindsM;
  std::vector<StateBind> mstates;
  std::vector<Bind*> outs_mp;
  std::vector<void*> d_mrst;  // 场景复位模板(设备), 与 mstates 一一对应
  const bool use_mp = mp_path != nullptr;
  if (use_mp) {
    // mp 输入名 → 感知输出名 (全等匹配, 不做子串)
    static const std::pair<const char*, const char*> mp_alias[] = {
        {"det_cls", "det_cls"},
        {"det_bbox", "det_bbox"},
        {"det_feat", "det_instance_feature"},
        {"det_anchor_embed", "det_anchor_embed"},
        {"det_instance_id", "det_instance_id"},
        {"map_cls", "map_cls"},
        {"map_feat", "map_instance_feature"},
        {"map_anchor_embed", "map_anchor_embed"},
        {"ego_feature_map", "ego_feature_map"},
    };
    auto find_bind = [&](const std::string& nm) -> Bind* {
      for (auto& b : binds)
        if (b.name == nm) return &b;
      return nullptr;
    };
    engineM = load_eng(mp_path);
    if (!engineM) fatal_exit(11, "init", "mp deserialize FAILED");
    ctxM = engineM->createExecutionContext();
    if (!ctxM) fatal_exit(11, "init", "mp ctx FAILED");
    int nbM = engineM->getNbIOTensors();    bindsM.resize(nbM);
    for (int i = 0; i < nbM; ++i) {
      const char* name = engineM->getIOTensorName(i);
      Bind& b = bindsM[i];
      b.name = name;
      b.dt = engineM->getTensorDataType(name);
      b.is_input = engineM->getTensorIOMode(name) ==
                   nvinfer1::TensorIOMode::kINPUT;
      size_t vol = 1;
      auto dims = engineM->getTensorShape(name);
      for (int d = 0; d < dims.nbDims; ++d) vol *= (size_t)dims.d[d];
      size_t es = b.dt == nvinfer1::DataType::kHALF
                      ? 2
                      : (b.dt == nvinfer1::DataType::kINT8 ? 1 : 4);
      b.bytes = vol * es;
      if (b.is_input) {
        if (!strcmp(name, "t_matrix")) {
          if (b.bytes != 16 * 4) fatal_exit(11, "init", "mp tmat size %zu", b.bytes);
          for (int p = 0; p < kPar; ++p) b.dev[p] = d_tmat[p];
          continue;
        }
        const char* src = nullptr;
        for (auto& al : mp_alias)
          if (!strcmp(name, al.first)) { src = al.second; break; }
        if (!src) {
          // mp 状态输入 (history_*/prev_*): 独立单缓冲, 两 parity 绑同一
          // 地址 —— 复位模板与反馈外旋都写 dev[0], 同流内定序, 与感知
          // 状态口径一致; 反馈对/零填在下面 mstates 一节接
          void* st1 = nullptr;
          if (cudaMalloc(&st1, b.bytes) != cudaSuccess) {
            fatal_exit(12, "init", "mp state %s alloc FAILED", name);
          }
          b.dev[0] = b.dev[1] = st1;
          continue;
        }
        Bind* sb = find_bind(src);
        if (!sb || sb->is_input) {
          fatal_exit(11, "init", "mp input %s: 感知输出 %s 不存在", name, src);
        }
        if (sb->bytes != b.bytes || sb->dt != b.dt) {
          fatal_exit(11, "init", "mp %s mismatch mp %zuB/%d vs per %zuB/%d",
                     name, b.bytes, (int)b.dt, sb->bytes, (int)sb->dt);
        }
        for (int p = 0; p < kPar; ++p) b.dev[p] = sb->dev[p];
      } else if (!strncmp(name, "next_", 5)) {
        // mp 状态反馈输出: 缓冲随输出分配, 反馈对在下面接
        for (int p = 0; p < kPar; ++p) {
          cudaMalloc(&b.dev[p], b.bytes);
          cudaMallocHost(&b.host[p], b.bytes);
        }
        outs_mp.push_back(&b);
      } else {
        for (int p = 0; p < kPar; ++p) {
          cudaMalloc(&b.dev[p], b.bytes);
          cudaMallocHost(&b.host[p], b.bytes);
        }
        outs_mp.push_back(&b);
      }
    }
    // mp 反馈对: prev/历史 输入 → next_ 输出 (规则: "next_"+输入名, 全部成立)
    for (auto& b : bindsM) {
      if (!b.is_input) continue;
      if (!strcmp(b.name.c_str(), "t_matrix")) continue;
      bool aliased = false;
      for (auto& al : mp_alias)
        if (b.name == al.first) { aliased = true; break; }
      if (aliased) continue;  // 感知直供输入, 非状态
      std::string next = "next_" + b.name;
      Bind* ob = nullptr;
      for (auto& x : bindsM)
        if (!x.is_input && x.name == next) { ob = &x; break; }
      if (!ob) fatal_exit(11, "init", "no mp output %s", next.c_str());
      mstates.push_back({&b, ob});
    }
    // 状态零填 + 场景复位模板 (prev id 全 -1, 其余全 0)
    for (auto& st : mstates) {
      bool idm1 = st.in->name == "prev_instance_id";
      std::vector<char> z(st.in->bytes, 0);
      if (idm1) {
        int* q = (int*)z.data();
        for (size_t i = 0; i < st.in->bytes / 4; ++i) q[i] = -1;
      }
      void* rst = nullptr;
      cudaMalloc(&rst, st.in->bytes);
      cudaMemcpy(rst, z.data(), st.in->bytes, cudaMemcpyHostToDevice);
      d_mrst.push_back(rst);
      cudaMemcpy(st.in->dev[0], z.data(), st.in->bytes, cudaMemcpyHostToDevice);
      printf("modelnode: mp state %s (%zu B, reset=%s)\n",
             st.in->name.c_str(), st.in->bytes, idm1 ? "-1" : "0");
    }
  }
  // mp 全量绑定 (init 一次 + 每帧 parity 重绑走同一函数)
  auto mp_bind_all = [&](int p) -> bool {
    for (auto& b : bindsM)
      if (!ctxM->setTensorAddress(b.name.c_str(), b.dev[p])) return false;
    return true;
  };
  if (use_mp) {
    if (!mp_bind_all(0)) fatal_exit(11, "init", "mp bind failed");
    printf("modelnode: mp %d tensors (%zu outs, %zu states)\n",
           (int)bindsM.size(), outs_mp.size(), mstates.size());
  }

  // ---- Q1-Q3 decode 源张量 (名字全等; 布局按口径定长断言) ----
  auto find_out = [&](const char* nm) -> Bind* {
    for (auto* b : outs)
      if (b->name == nm) return b;
    return nullptr;
  };
  Bind* b_det_cls = find_out("det_cls");
  Bind* b_det_q = find_out("det_quality");
  Bind* b_det_bbox = find_out("det_bbox");
  Bind* b_det_id = find_out("det_instance_id");
  Bind* b_map_cls = find_out("map_cls");
  Bind* b_map_pts = find_out("map_pts");
  bool can_decode = b_det_cls && b_det_q && b_det_bbox && b_det_id &&
                    b_map_cls && b_map_pts;
  if (can_decode) {
    struct { Bind* b; size_t want; const char* nm; } chk[] = {
        {b_det_cls, (size_t)post::kDetAnchors * post::kDetCls * 4, "det_cls"},
        {b_det_q, (size_t)post::kDetAnchors * 2 * 4, "det_quality"},
        {b_det_bbox, (size_t)post::kDetAnchors * 11 * 4, "det_bbox"},
        {b_det_id, (size_t)post::kDetAnchors * 4, "det_instance_id"},
        {b_map_cls, (size_t)post::kMapAnchors * post::kMapCls * 4, "map_cls"},
        {b_map_pts, (size_t)post::kMapAnchors * post::kMapPts * 2 * 4,
         "map_pts"},
    };
    for (auto& c : chk)
      if (c.b->bytes != c.want) {
        fatal_exit(11, "init", "%s bytes=%zu want=%zu (decode 口径失配)",
                   c.nm, c.b->bytes, c.want);
      }
    printf("modelnode: decode on (det_thr=%.3f topk=%d map_thr=%.3f)\n",
           det_thr, det_topk, map_thr);
  } else {
    printf("modelnode: decode tensors missing, mailbox/json disabled\n");
  }
  // ---- Step2: GPU 后处理 (默认 on; --postproc-cpu 回退 CPU; --parity 每
  //      帧同输入 CPU 复算对拍打 PPAR 行, 门禁用). decode 核只依赖 hd 输出,
  //      捕进 gH/gB graph 尾部; 失败自动退 CPU, 精度语义不变.
  pp::PPWs ppw;  // ppw 不叫 pp: main 尾部出口统计有 lambda pp() 撞名
  bool pp_gpu = false;
  static_assert(pp::kTopkCap >= res::kDetCap, "pp det cap < mailbox det cap");
  static_assert(pp::kMapCap == res::kMapCap, "pp/map capacity mismatch");
  if (can_decode && !pp_cpu) {
    char perr[256] = {0};
    if (pp::pp_init(&ppw, perr, sizeof(perr))) {
      pp_gpu = true;
      printf("modelnode: postproc GPU on (CUB radix sort)%s\n",
             pp_parity ? " +parity" : "");
    } else {
      printf("modelnode: postproc GPU init failed (%s), decode on CPU\n",
             perr);
    }
  }
  if (pp_parity && !pp_gpu) {
    printf("modelnode: --parity 需要 GPU 后处理, 忽略\n");
    pp_parity = false;
  }
  const uint64_t cfg_hash = fnv1a(
      std::string(engine_path) + "|" + (hd_path ? hd_path : "") + "|" +
      (mp_path ? mp_path : "") + "|" + plugin_so + "|det_thr=" +
      std::to_string(det_thr) + "|map_thr=" + std::to_string(map_thr) +
      "|topk=" + std::to_string(det_topk) +
      "|pp=" + (pp_gpu ? "gpu" : "cpu"));

  // dump 目录预建 (落盘移出关键路径); out_dir 本身无论是否 dump 都要建
  {
    std::string cmd = "mkdir -p " + out_dir;
    if (system(cmd.c_str()) != 0)
      fatal_exit(10, "init", "mkdir %s failed", out_dir.c_str());
  }
  if (!no_dump) {
    for (long k = 0; k < n_frames; ++k) {
      char d[512];
      snprintf(d, sizeof(d), "mkdir -p %s/out_%02ld", out_dir.c_str(), k);
      if (system(d) != 0) fatal_exit(10, "init", "mkdir %s failed", d);
      if (use_mp) {
        snprintf(d, sizeof(d), "mkdir -p %s/outm_%02ld", out_dir.c_str(), k);
        if (system(d) != 0) fatal_exit(10, "init", "mkdir %s failed", d);
      }
    }
  }
  // dump helper: 从 pinned host[p] 落盘 (GPU 之外, 纯 CPU)
  auto dump_frame = [&](long k, int p) {
    char d[512];
    snprintf(d, sizeof(d), "%s/out_%02ld", out_dir.c_str(), k);
    std::string manifest;
    for (auto* b : outs) {
      std::string fn = b->name + ".bin";
      FILE* g = fopen((std::string(d) + "/" + fn).c_str(), "wb");
      fwrite(b->host[p], 1, b->bytes, g);
      fclose(g);
      const char* dts = b->dt == nvinfer1::DataType::kINT32 ? "i32" : "f32";
      manifest += b->name + "\t" + dts + "\t" + fn + "\n";
    }
    FILE* g = fopen((std::string(d) + "/manifest.tsv").c_str(), "wb");
    fwrite(manifest.data(), 1, manifest.size(), g);
    fclose(g);
    if (use_mp) {
      snprintf(d, sizeof(d), "%s/outm_%02ld", out_dir.c_str(), k);
      std::string mf;
      for (auto* b : outs_mp) {
        std::string fn = b->name + ".bin";
        FILE* q = fopen((std::string(d) + "/" + fn).c_str(), "wb");
        fwrite(b->host[p], 1, b->bytes, q);
        fclose(q);
        const char* dts = b->dt == nvinfer1::DataType::kINT32 ? "i32" : "f32";
        mf += b->name + "\t" + dts + "\t" + fn + "\n";
      }
      FILE* q = fopen((std::string(d) + "/manifest.tsv").c_str(), "wb");
      fwrite(mf.data(), 1, mf.size(), q);
      fclose(q);
    }
  };

  // ---- 结果信箱 (提前到自检前创建: 自检失败要发 1Hz SELFTEST_FAIL 心跳) --
  char rerr[256];
  res::Mailbox* mailbox = res::Mailbox::create(mailbox_name.c_str(), rerr,
                                               sizeof(rerr));
  if (!mailbox) {
    fatal_exit(12, "init", "mailbox: %s", rerr);
  }
  printf("modelnode: mailbox sp_res_%s ready\n", mailbox_name.c_str());
  telemetry_start(out_dir.c_str());  // Phase C: 1Hz env+perf 遥测线程

  // ---- B1: 安全探测器 (状态机 + 设备 absmax 标量 + 注入钩子) ----
  const saf::Config saf_cfg = saf::load_config();
  saf::Safety safety(saf_cfg);
  int* d_saf[kPar] = {nullptr, nullptr};  // absmax 标量, 按 parity 各一份:
  float* h_saf[kPar] = {nullptr, nullptr}; // complete_frame(k-2) 读 parity p
                                           // 时, 帧 k 尚未提交覆写 (迭代内
                                           // 先收割后提交), 单标量会被跨帧
                                           // 覆写所以必须双份
  if (saf_cfg.en) {
    for (int q = 0; q < kPar; ++q) {
      cudaMalloc(&d_saf[q], 4);
      cudaMallocHost(&h_saf[q], 4);
    }
  }
  long inject_n = -1, inject_period = 0;  // SP_INJECT_NAN 测试钩子 (默认关)
  if (const char* e = getenv("SP_INJECT_NAN")) inject_n = atol(e);
  if (const char* e = getenv("SP_INJECT_NAN_PERIOD"))
    inject_period = atol(e);

  // ---- events: 每 parity 一组, 读上一轮再复用 ----
  cudaEvent_t ev_preA[kPar], ev_preB[kPar], ev_inf0[kPar], ev_inf1[kPar],
      ev_post[kPar], ev_b2[kPar], ev_hd[kPar];
  for (int p = 0; p < kPar; ++p) {
    cudaEventCreate(&ev_preA[p]);
    cudaEventCreate(&ev_preB[p]);
    cudaEventCreate(&ev_inf0[p]);
    cudaEventCreate(&ev_inf1[p]);
    cudaEventCreate(&ev_post[p]);
    cudaEventCreate(&ev_b2[p]);
    cudaEventCreate(&ev_hd[p]);
  }

  // ---- warmup: 零图交替预热两个 ctx (不消费) ----
  if (warmup > 0) {
    for (int i = 0; i < warmup; ++i) {
      int p = i & 1;
      cudaMemset(d_img[p], 0, pre.out_bytes());
      cudaMemset(d_proj[p], 0, 6 * 16 * 4);
      cudaMemset(d_tmat[p], 0, 16 * 4);
      cudaMemset(d_dt[p], 0, 4);
      if (use_hd && !ctxBB[p]->enqueueV3(dual ? eng_streamB : eng_stream)) {
        fatal_exit(12, "warmup", "bb2 enqueue FAILED");
      }
      if (!ctx[p]->enqueueV3(eng_stream)) {
        fatal_exit(12, "warmup", "enqueue FAILED");
      }
      if (use_mp) {
        if (!mp_bind_all(p) || !ctxM->enqueueV3(eng_stream)) {
          fatal_exit(12, "warmup", "mp enqueue FAILED");
        }
      }
      cudaStreamSynchronize(eng_stream);
      if (dual) cudaStreamSynchronize(eng_streamB);
    }
    printf("modelnode: warmup %d done\n", warmup);
  }

  // ---- B2: 开机自检 (--selftest) / 帧0金标采集 (--selftest-dump) ----
  // 自检 = 金标工件指纹(md5) + 帧0 全链推理 + 小输出张量容差比较 (跨 run
  // 非 bit 确定 —— M7 定案, 严禁 hash). 自检帧走与非图主链完全相同的
  // eager 路径 (bb2→hd→反馈→mp), 输入 = manifest 帧0 的 6 路 NV12 直接
  // 读盘 (root=manifest 目录), 与环内字节同源. 运行完必须把时序状态恢复
  // 零状态 (否则真帧0 的首帧口径被污染).
  bool selftest_fail_pub = false;  // OVERRIDE 时继续发布, 但状态标 SELFTEST_FAIL
  std::vector<Bind*> self_cmp;
  {
    static const char* cmp_names[] = {
        "det_cls", "det_quality", "det_bbox", "map_cls", "map_pts",
        "motion_cls", "plan_cls", "plan_reg", "plan_status"};
    for (const char* nm : cmp_names) {
      for (Bind* b : outs)
        if (b->name == nm) { self_cmp.push_back(b); break; }
      if (use_mp)
        for (Bind* b : outs_mp)
          if (b->name == nm &&
              (self_cmp.empty() || self_cmp.back()->name != nm)) {
            self_cmp.push_back(b);
            break;
          }
    }
  }
  // 状态恢复零态 (自检帧后 / 也供 init 复查): eng_stream 异步 D2D + 同步
  auto zero_states_all = [&]() {
    for (size_t i = 0; i < states.size(); ++i)
      cudaMemcpyAsync(states[i].in->dev[0], d_rst[i], states[i].in->bytes,
                      cudaMemcpyDeviceToDevice, eng_stream);
    for (size_t i = 0; i < mstates.size(); ++i)
      cudaMemcpyAsync(mstates[i].in->dev[0], d_mrst[i], mstates[i].in->bytes,
                      cudaMemcpyDeviceToDevice, eng_stream);
    cudaStreamSynchronize(eng_stream);
  };
  // 帧0 全链 eager 推理, 完成后被比较张量已 D2H 到 host[0]. false=运行失败
  auto selftest_frame0 = [&]() -> bool {
    std::string root = manifest_path;
    size_t sl = root.find_last_of('/');
    root = sl == std::string::npos ? "." : root.substr(0, sl);
    const size_t cam_bytes = (size_t)man.pp.src_w * man.pp.src_h * 3 / 2;
    std::vector<char> nv12(cam_bytes * 6);
    for (int c = 0; c < 6; ++c) {
      std::string pf = root + "/" + man.frames[0].cam_path[c];
      FILE* g = fopen(pf.c_str(), "rb");
      if (!g) {
        fprintf(stderr, "selftest: open %s failed\n", pf.c_str());
        return false;
      }
      size_t rd = fread(nv12.data() + c * cam_bytes, 1, cam_bytes, g);
      fclose(g);
      if (rd != cam_bytes) {
        fprintf(stderr, "selftest: short read %s (%zu/%zu)\n", pf.c_str(), rd,
                cam_bytes);
        return false;
      }
    }
    float* d_self = nullptr;
    if (cudaMalloc(&d_self, nv12.size()) != cudaSuccess) return false;
    uint8_t* d_self_u = (uint8_t*)d_self;
    float proj[96];
    make_projection(man, 0, proj);
    float tmat[16];
    for (int i = 0; i < 16; ++i) tmat[i] = i % 5 == 0 ? 1.f : 0.f;
    float dt = 0.5f;
    cudaMemcpyAsync(d_self_u, nv12.data(), nv12.size(), cudaMemcpyHostToDevice,
                    eng_stream);
    cudaMemcpyAsync(d_proj[0], proj, 96 * 4, cudaMemcpyHostToDevice,
                    eng_stream);
    cudaMemcpyAsync(d_tmat[0], tmat, 16 * 4, cudaMemcpyHostToDevice,
                    eng_stream);
    cudaMemcpyAsync(d_dt[0], &dt, 4, cudaMemcpyHostToDevice, eng_stream);
    pre.run(d_self_u, cam_bytes, d_img[0], eng_stream);
    bool ok = use_hd ? ctxBB[0]->enqueueV3(eng_stream) &&
                         ctx[0]->enqueueV3(eng_stream)
                     : ctx[0]->enqueueV3(eng_stream);
    if (ok)
      for (auto& st : states)
        cudaMemcpyAsync(st.in->dev[0], st.out->dev[0], st.in->bytes,
                        cudaMemcpyDeviceToDevice, eng_stream);
    if (ok && use_mp) {
      for (size_t si = 0; si < mstates.size(); ++si)
        cudaMemcpyAsync(mstates[si].in->dev[0], d_mrst[si],
                        mstates[si].in->bytes, cudaMemcpyDeviceToDevice,
                        eng_stream);
      ok = mp_bind_all(0) && ctxM->enqueueV3(eng_stream);
      if (ok)
        for (auto& st : mstates)
          cudaMemcpyAsync(st.in->dev[0], st.out->dev[0], st.in->bytes,
                          cudaMemcpyDeviceToDevice, eng_stream);
    }
    if (ok) cudaStreamSynchronize(eng_stream);
    cudaFree(d_self);
    if (!ok || cudaGetLastError() != cudaSuccess) return false;
    for (Bind* b : self_cmp)
      cudaMemcpy(b->host[0], b->dev[0], b->bytes, cudaMemcpyDeviceToHost);
    return true;
  };
  if (selftest_dump || use_selftest) {
    printf("modelnode: selftest frame0 run (cmp=%zu tensors)\n",
           self_cmp.size());
    if (!selftest_frame0())
      fatal_exit(12, "selftest", "frame0 pipeline run failed");
    if (selftest_dump) {
      char cmd[640];
      snprintf(cmd, sizeof(cmd), "mkdir -p %s/frame0", selftest_dump);
      if (system(cmd) != 0) fatal_exit(10, "selftest", "mkdir golden failed");
      for (Bind* b : self_cmp) {
        std::string pf = std::string(selftest_dump) + "/frame0/" + b->name +
                         ".bin";
        FILE* g = fopen(pf.c_str(), "wb");
        fwrite(b->host[0], 1, b->bytes, g);
        fclose(g);
      }
      printf("GOLDEN_DUMP_DONE %s (%zu tensors)\n", selftest_dump,
             self_cmp.size());
      return 0;  // 工具模式: 落盘即出
    }
    // ---- 指纹校验 (meta.txt: key=value; 金标过期防护) ----
    std::string meta_path = golden_dir + "/meta.txt";
    FILE* mf = fopen(meta_path.c_str(), "r");
    if (!mf) fatal_exit(15, "selftest", "open %s failed", meta_path.c_str());
    struct FP { std::string key, path; } fps[] = {
        {"bb2_md5", engine_path},
        {"main_md5", use_hd ? hd_path : engine_path},
        {"mp_md5", use_mp ? mp_path : engine_path},
        {"plugin_md5", plugin_so},
    };
    int fp_bad = 0, fp_chk = 0;
    char ln[512];
    while (fgets(ln, sizeof(ln), mf)) {
      char key[64], val[160];
      if (sscanf(ln, "%63s = %159s", key, val) != 2) continue;
      for (auto& fp : fps) {
        if (key != fp.key || fp.path.empty()) continue;
        ++fp_chk;
        std::string got = md5sum_file(fp.path.c_str());
        if (got.empty() || got != val) {
          fprintf(stderr, "selftest: fingerprint %s MISMATCH (%s)\n", key,
                  got.empty() ? "unreadable" : got.c_str());
          ++fp_bad;
        }
      }
    }
    fclose(mf);
    if (fp_chk == 0)
      fatal_exit(15, "selftest", "meta.txt has no fingerprint entries");
    if (fp_bad) fatal_exit(15, "selftest", "fingerprint mismatch n=%d "
                                          "(金标过期, 重新 gen)", fp_bad);
    // ---- 容差比较 ----
    saf::GoldenTol gt;
    if (!saf::load_tol(golden_dir.c_str(), &gt))
      fatal_exit(15, "selftest", "load tol.txt failed (%s)", golden_dir.c_str());
    int rc = 0;
    for (size_t t = 0; t < gt.names.size(); ++t) {
      Bind* b = nullptr;
      for (Bind* x : self_cmp)
        if (x->name == gt.names[t]) { b = x; break; }
      if (!b) {
        fprintf(stderr, "selftest: golden tensor %s not bound\n",
                gt.names[t].c_str());
        rc = 2;
        break;
      }
      double worst = 0;
      size_t at = 0;
      int bad = saf::compare_bin(golden_dir.c_str(), gt.names[t], b->host[0],
                                 b->bytes, gt.tol[t], &worst, &at);
      if (bad < 0) {
        fprintf(stderr, "selftest: golden bin %s missing/short\n",
                gt.names[t].c_str());
        rc = 2;
        break;
      }
      printf("selftest: %-12s tol=%.4g worst=%.4g bad=%d\n", gt.names[t].c_str(),
             gt.tol[t], worst, bad);
      if (bad > 0) rc = 1;
    }
    zero_states_all();  // 自检帧污染的时序状态恢复零态 (成功失败都要)
    if (rc == 2) fatal_exit(15, "selftest", "golden infrastructure broken");
    if (rc == 1) {
      const char* ov = getenv("SP_SELFTEST_OVERRIDE");
      if (ov && atoi(ov)) {
        printf("modelnode: SELFTEST FAIL but SP_SELFTEST_OVERRIDE=1, "
               "DEGRADED continue (信箱标 SELFTEST_FAIL)\n");
        selftest_fail_pub = true;
      } else {
        // 阻止 ACTIVE (spec §3 决策3): 节点存活, 1Hz SELFTEST_FAIL 心跳,
        // det/map 清零, last_valid_seq=0; 等人工放行/修复. SIGTERM 即退 0.
        printf("modelnode: SELFTEST FAIL → 存活 + 1Hz SELFTEST_FAIL 心跳, "
               "不发布有效结果 (SP_SELFTEST_OVERRIDE=1 可放行)\n");
        fflush(stdout);
        while (!g_stop) {
          res::ResultMsg hm;
          memset(&hm, 0, sizeof(hm));
          hm.magic = res::kMagic;
          hm.version = res::kVer;
          hm.header_size = (uint16_t)offsetof(res::ResultMsg, det);
          hm.ts_capture_ns = now_real_ns();
          hm.config_hash = cfg_hash;
          snprintf(hm.plugin_path, res::kPluginPathMax, "%s", plugin_so);
          hm.status = res::kStatusSelftestFail;
          hm.reason = res::kReasonSelftest;
          hm.last_valid_seq = 0;
          hm.crc = res::msg_crc(hm, crc32);  // det/map 全零的 crc ≠ 0, 不算
                                             // 会被读端 crc 校验整帧拒收
          mailbox->publish(hm);
          struct timespec ts = {1, 0};
          nanosleep(&ts, nullptr);
        }
        printf("modelnode: SIGTERM in selftest-fail heartbeat, exit 0\n");
        return 0;
      }
    } else {
      printf("modelnode: SELFTEST PASS (%zu tensors, golden %s)\n",
             gt.names.size(), golden_dir.c_str());
    }
  }

  // ---- CUDA graph: 推理+反馈按 parity 各捕获 (M4 实测项) ----
  // 拆分模式两张: gB[p]=bb2, gH[p]=hd+感知反馈 —— 事件可夹中间分段计时;
  // 单引擎模式一张: gB[p]=推理+反馈 (M4 原语义). mp 不捕 (M7 再议).
  cudaGraphExec_t gB[kPar] = {nullptr, nullptr};
  cudaGraphExec_t gH[kPar] = {nullptr, nullptr};
  if (use_graph) {
    for (int p = 0; p < kPar; ++p) {
      cudaStream_t sB = dual ? eng_streamB : eng_stream;
      cudaStreamSynchronize(sB);
      cudaStreamBeginCapture(sB, cudaStreamCaptureModeGlobal);
      bool ok = use_hd ? ctxBB[p]->enqueueV3(sB) : ctx[p]->enqueueV3(sB);
      if (ok && !use_hd)
        for (auto& st : states)
          cudaMemcpyAsync(st.in->dev[0], st.out->dev[p], st.in->bytes,
                          cudaMemcpyDeviceToDevice, sB);
      // Step2: 单引擎模式 decode 捕进 gB 尾部 (源/输出地址按 parity 固定)
      if (ok && !use_hd && pp_gpu)
        pp::pp_decode(ppw, p, (const float*)b_det_cls->dev[p],
                      (const float*)b_det_q->dev[p],
                      (const float*)b_det_bbox->dev[p],
                      (const int32_t*)b_det_id->dev[p],
                      (const float*)b_map_cls->dev[p],
                      (const float*)b_map_pts->dev[p], det_topk, det_thr,
                      map_thr, sB);
      cudaGraph_t g = nullptr;
      if (cudaStreamEndCapture(sB, &g) != cudaSuccess || !ok) {
        printf("modelnode: graph capture FAILED (p=%d), fallback non-graph\n",
               p);
        use_graph = false;
        break;
      }
      size_t nn = 0;
      cudaGraphGetNodes(g, nullptr, &nn);
      if (cudaGraphInstantiate(&gB[p], g, nullptr, nullptr, 0) !=
              cudaSuccess ||
          nn == 0) {
        printf("modelnode: graph instantiate FAILED (nodes=%zu)\n", nn);
        use_graph = false;
        break;
      }
      cudaGraphDestroy(g);
      printf("modelnode: graphB[%d] captured (%zu nodes)\n", p, nn);
      if (use_hd) {
        cudaStreamSynchronize(eng_stream);
        cudaStreamBeginCapture(eng_stream, cudaStreamCaptureModeGlobal);
        ok = ctx[p]->enqueueV3(eng_stream);
        if (ok)
          for (auto& st : states)
            cudaMemcpyAsync(st.in->dev[0], st.out->dev[p], st.in->bytes,
                            cudaMemcpyDeviceToDevice, eng_stream);
        // Step2: decode 只依赖 hd 输出, 捕进 gH 尾部 (不必等 mp)
        if (ok && pp_gpu)
          pp::pp_decode(ppw, p, (const float*)b_det_cls->dev[p],
                        (const float*)b_det_q->dev[p],
                        (const float*)b_det_bbox->dev[p],
                        (const int32_t*)b_det_id->dev[p],
                        (const float*)b_map_cls->dev[p],
                        (const float*)b_map_pts->dev[p], det_topk, det_thr,
                        map_thr, eng_stream);
        g = nullptr;
        if (cudaStreamEndCapture(eng_stream, &g) != cudaSuccess || !ok) {
          printf("modelnode: hd graph capture FAILED (p=%d)\n", p);
          use_graph = false;
          break;
        }
        nn = 0;
        cudaGraphGetNodes(g, nullptr, &nn);
        if (cudaGraphInstantiate(&gH[p], g, nullptr, nullptr, 0) !=
                cudaSuccess ||
            nn == 0) {
          printf("modelnode: hd graph instantiate FAILED (nodes=%zu)\n", nn);
          use_graph = false;
          break;
        }
        cudaGraphDestroy(g);
        printf("modelnode: graphH[%d] captured (%zu nodes)\n", p, nn);
      }
    }
  }

  // 引擎就绪后才注册为消费者 —— filesrc --wait-cons 以此为发布起点,
  // 保证 node 从 seq 1 开始消费, seq↔manifest 严格对齐.
  // watchdog 在图捕获完成后、进主循环前启动 (冷启动/加载期不设防).
  watch_start();
  const int32_t cid = bus->register_consumer();
  if (cid < 0) fatal_exit(11, "init", "no consumer slot");
  printf("modelnode: consumer registered, ready\n");

  // ---- 主循环 (默认流水线: 提交不阻塞, CPU 只在完成帧处同步) ----
  uint64_t last_seq = 0;
  uint64_t seq_base = 0;  // resync 基线: 中途接入时设为 首帧seq-1, 之后
                          // 期望 seq = seq_base + submitted + 1
  uint32_t cur_scene = 0xFFFFFFFFu;
  bool have_prev = false;
  double prev_l2g[16];
  int64_t prev_ts = 0;
  long done = 0;  // 已完成(后处理读完)帧数
  std::deque<std::pair<FrameView, cudaEvent_t>> relq;  // fence 异步释放
  std::string logpath = out_dir + "/frame_log.tsv";
  // 列口径: svc_ms = acquire 返回→post 同步 (真实服务延迟); acq_ms =
  // acquire 等待. 2026-11-27 前旧日志 svc 含等源, 需用 svc-acq 归一.
  FILE* flog = fopen(logpath.c_str(), "w");
  if (flog) setvbuf(flog, nullptr, _IOLBF, 0);
  if (flog)
    fprintf(flog, "seq\tpre_ms\tinfer_ms\tpost_ms\tgpu_ms\tsvc_ms\tacq_ms"
                  "\tready_ns\tbb2_ms\thd_ms\tmp_ms"
                  "\tgpu_temp_c\tcpu_temp_c\tsm_clock_mhz"
                  "\tskip_lag\tskip_wd\n");

  // ---- JSON 旁路 ----
  FILE* fjson = nullptr;
  if (!no_dump) {
    fjson = fopen((out_dir + "/result.jsonl").c_str(), "w");
    if (fjson) setvbuf(fjson, nullptr, _IOLBF, 0);
  }

  // 每帧提交时留档 (收割时填进结果消息; complete_frame 只看帧号)
  std::vector<uint64_t> f_seq(n_frames, 0);
  std::vector<int64_t> f_ts(n_frames, 0);
  std::vector<int64_t> f_acq_ns(n_frames, 0);  // acquire 墙钟 (frame_age 基准)
  std::vector<uint32_t> f_scene(n_frames, 0), f_flags(n_frames, 0);
  // B1: 最近一次 NOMINAL 结果快照 (LATCH 时持续发布它 + 真实旧化)
  res::ResultMsg last_valid_msg;
  memset(&last_valid_msg, 0, sizeof(last_valid_msg));
  bool have_valid = false;
  float plan_worst_a = 0, plan_worst_k = 0;  // plan 检查诊断量 (校准)

  std::vector<double> s_pre, s_inf, s_post, s_svc, s_dec, s_json;
  std::vector<double> s_b2, s_hdms, s_mp;
  // 常驻 --loop 下逐帧 push 无界增长 = 慢泄漏 (8h 浸泡实测 +2MB/h):
  // 到帽就地抽稀一半, 容量封顶 ~10 万样本/向量, 出口百分位统计意义不变
  auto stat_feed = [](std::vector<double>& v, double x) {
    static const size_t kStatCap = 100000;
    if (v.size() >= kStatCap) {
      size_t w = 0;
      for (size_t r = 0; r < v.size(); r += 2) v[w++] = v[r];
      v.resize(w);
    }
    v.push_back(x);
  };
  std::vector<double> t_acq(n_frames, 0.0), acq_ms_v(n_frames, 0.0);
  // M10: 跳序/弃帧累计 (标量, 不入 s_* 抽稀向量) + 弃帧哨兵
  // (complete_frame 对 void 帧只推进游标, 不产出/不发布/不记日志)
  unsigned long long s_skip_lag = 0, s_skip_wd = 0;
  std::vector<uint8_t> f_void(n_frames, 0);
  // 弃帧 60s 滑窗 (≥3 → LATCH, 接 Phase B 报警路径); 仅主线程触碰
  int64_t skipwd_ts[8] = {0};
  int skipwd_n = 0;
  double t_first_ready = 0, t_last_ready = 0;
  long submitted = 0;

  // M10: LATCH 发布块 (原 safety 分支内联, 提取复用): 持续发布 last_valid
  // + 真实旧化, 宽限 SP_DIV_GRACE_MS 后 exit 14. 注意全零消息 crc≠0,
  // 必须显式补算 msg_crc (Phase B 坑).
  auto latch_exit = [&](uint8_t reason, const char* why) {
    uint32_t lv = have_valid ? (uint32_t)last_valid_msg.seq : 0;
    fprintf(stderr,
            "safety: LATCH reason=%u (%s) at seq=%lu nan=%u div=%u "
            "last_valid=%u → 宽限 %.0fms\n",
            reason, why, (unsigned long)watch_seq_get(), safety.nan_hits,
            safety.div_hits, lv, saf_cfg.grace_ms);
    res::ResultMsg lm = last_valid_msg;
    if (!have_valid) {
      memset(&lm, 0, sizeof(lm));
      lm.magic = res::kMagic;
      lm.version = res::kVer;
      lm.header_size = (uint16_t)offsetof(res::ResultMsg, det);
      lm.ts_capture_ns = now_real_ns();
      lm.config_hash = cfg_hash;
    }
    lm.crc = res::msg_crc(lm, crc32);  // crc 只盖 det/map 区, 循环内改
                                       // 状态/年龄不影响; !have_valid 时
                                       // 全零 crc ≠ 0 必须补算
    int64_t t0 = watch_now_ms();
    while (!g_stop &&
           (watch_now_ms() - t0) < (int64_t)saf_cfg.grace_ms) {
      lm.status = res::kStatusDegLatch;
      lm.reason = reason;
      lm.resets_60s = safety.resets_60s;
      lm.nan_hits = safety.nan_hits;
      lm.div_hits = safety.div_hits;
      int64_t a = (now_real_ns() - lm.ts_capture_ns) / 1000000;
      lm.frame_age_ms =
          (uint16_t)(a < 0 ? 0 : (a > 65535 ? 65535 : a));
      mailbox->publish(lm);
      watch_touch(kWsIo);  // 宽限环 = 我方控制路径, 不设防
      struct timespec ts = {0, 200 * 1000000L};
      nanosleep(&ts, nullptr);
    }
    fatal_exit(14, "latch", "%s", why);
  };
  // M10: watchdog 连续弃帧 60s 滑窗 ≥3 → LATCH (reason=StageFail),
  // 接 Phase B 报警路径
  auto skipwd_push = [&](int64_t now) {
    skipwd_ts[skipwd_n % 8] = now;
    skipwd_n += 1;
    int recent = 0;
    for (int i = 0; i < 8 && i < skipwd_n; ++i)
      if (now - skipwd_ts[i] <= 60000) recent += 1;
    if (recent >= 3)
      latch_exit(res::kReasonStageFail, "watchdog_abandon");
  };

  // 最近一次完整 GPU 链耗时 (pre→post), 供自适应收割判断源节拍是否足够慢.
  // 首帧前给保守值 50ms (Orin 实测链 ~44ms), 避免启动期误判.
  double last_gpu_ms = 50.0;
  // 完成帧 j: 等 post D2H → 读事件耗时 → dump → 记日志
  auto complete_frame = [&](long j) {
    if (f_void[j]) { done = j + 1; return; }  // M10: 弃帧只推进游标
    watch_touch(kWsPost);
    watch_maybe_hang(kWsPost, j);
    int64_t wpost0 = watch_now_ms();
    int p = (int)(j & 1);
    cudaEventSynchronize(ev_post[p]);  // 每帧必记 (生产也搬 decode 源+mp 输出)
    float pre_ms = 0, inf_ms = 0, post_ms = 0, gpu_ms = 0;
    float b2_ms = 0, hd_ms = 0, mp_ms = 0;
    cudaEventElapsedTime(&pre_ms, ev_preA[p], ev_preB[p]);
    cudaEventElapsedTime(&inf_ms, ev_inf0[p], ev_inf1[p]);
    cudaEventElapsedTime(&b2_ms, ev_inf0[p], ev_b2[p]);
    cudaEventElapsedTime(&hd_ms, ev_b2[p], ev_hd[p]);
    cudaEventElapsedTime(&mp_ms, ev_hd[p], ev_inf1[p]);
    cudaEventElapsedTime(&post_ms, ev_inf1[p], ev_post[p]);
    cudaEventElapsedTime(&gpu_ms, ev_preA[p], ev_post[p]);
    last_gpu_ms = gpu_ms;
    // 设防段只盖 GPU 同步等待 (hang 在这里现形); 落盘/解码/发布是 IO
    watch_record(kWsPost, (double)(watch_now_ms() - wpost0));
    // Phase C 遥测: 事件链实测的分段耗时喂同一份 512 帧窗 (也让 watchdog
    // 的 bb2/hd/mp deadline 有真实 p50, 不再吃 2s 地板)
    watch_record(kWsBB2, b2_ms);
    watch_record(kWsHD, hd_ms);
    watch_record(kWsMP, mp_ms);
    watch_touch(kWsIo);
    // M10 tier1 排干点 D (post 同步返回后): 卡在 decode 前放弃本帧,
    // 信箱保持上一帧内容 (lage 自然旧化, fail-visible)
    if (watch_abandon_take()) {
      f_void[j] = 1;
      ++s_skip_wd;
      fprintf(stderr,
              "watch: frame abandoned k=%ld at=post-sync skip_total=%llu\n",
              j, s_skip_wd);
      skipwd_push(watch_now_ms());
      done = j + 1;
      return;
    }
    double ready = now_ns();
    if (!t_first_ready) t_first_ready = ready;
    t_last_ready = ready;
    if (!no_dump) dump_frame(j, p);
    // ---- Q1-Q3: decode → 信箱发布 → JSON 旁路 (host 侧, 数据源二选一) ----
    if (can_decode) {
      double t_d0 = now_ns();
      static post::DetOut dets_buf[res::kDetCap];
      static post::MapOut maps_buf[res::kMapCap];
      static post::DetOut dets_cpu[res::kDetCap];   // --parity 对拍侧
      static post::MapOut maps_cpu[res::kMapCap];
      static int32_t nout_cpu[res::kDetCap];
      post::DetOut* dets = dets_buf;
      post::MapOut* maps = maps_buf;
      int nd = 0, nm = 0;
      if (pp_gpu) {
        // GPU decode 结果 (post_stream 已搬完: ev_post 同步在上方)
        nd = ppw.h_cnt[p][0];
        nm = ppw.h_cnt[p][1];
        dets = ppw.h_det[p];
        maps = ppw.h_map[p];
      } else {
        nd = post::det_decode((const float*)b_det_cls->host[p],
                              (const float*)b_det_q->host[p],
                              (const float*)b_det_bbox->host[p],
                              (const int32_t*)b_det_id->host[p],
                              det_topk, det_thr, dets_buf);
        nm = post::map_decode((const float*)b_map_cls->host[p],
                              (const float*)b_map_pts->host[p],
                              map_thr, maps_buf);
      }
      if (pp_parity) {
        // Step2 门禁: 同帧 CPU 复算 vs GPU. det 序可因 sigmoid/expf ULP 差
        // 在近分 tie 处互换 → 按 n 配对; map 序确定性 (类别优先) 逐槽比.
        int cd = post::det_decode((const float*)b_det_cls->host[p],
                                  (const float*)b_det_q->host[p],
                                  (const float*)b_det_bbox->host[p],
                                  (const int32_t*)b_det_id->host[p],
                                  det_topk, det_thr, dets_cpu, nout_cpu);
        int cm = post::map_decode((const float*)b_map_cls->host[p],
                                  (const float*)b_map_pts->host[p],
                                  map_thr, maps_cpu);
        double ws = 0, wg = 0;
        const char* bad = nullptr;
        if (nd != cd || nm != cm) bad = "CNT";
        for (int i = 0; i < nd && !bad; ++i) {
          int jc = i;
          if (ppw.h_nout[p][i] != nout_cpu[i]) {
            for (jc = 0; jc < cd; ++jc)
              if (nout_cpu[jc] == ppw.h_nout[p][i]) break;
            if (jc >= cd) { bad = "DET_SET"; break; }
          }
          const post::DetOut& a = dets[i];
          const post::DetOut& b = dets_cpu[jc];
          if (a.label != b.label || a.id != b.id) { bad = "DET_LBL"; break; }
          ws = std::max(ws, (double)std::fabs(a.score - b.score));
          const float ga[9] = {a.x, a.y, a.z, a.w, a.l, a.h, a.yaw, a.vx, a.vy};
          const float gb[9] = {b.x, b.y, b.z, b.w, b.l, b.h, b.yaw, b.vx, b.vy};
          for (int q2 = 0; q2 < 9; ++q2)
            wg = std::max(wg, (double)std::fabs(ga[q2] - gb[q2]));
        }
        for (int i = 0; i < nm && !bad; ++i) {
          const post::MapOut& a = maps[i];
          const post::MapOut& b = maps_cpu[i];
          if (a.label != b.label) { bad = "MAP_LBL"; break; }
          ws = std::max(ws, (double)std::fabs(a.score - b.score));
          for (int q2 = 0; q2 < post::kMapPts * 2; ++q2) {
            const float* ap = &a.pts[0][0];
            const float* bp = &b.pts[0][0];
            wg = std::max(wg, (double)std::fabs(ap[q2] - bp[q2]));
          }
        }
        printf("modelnode: PPAR k=%ld det %d/%d map %d/%d "
               "worst_s=%.2e worst_g=%.2e %s\n",
               j, nd, cd, nm, cm, ws, wg,
               bad ? bad
                   : (ws <= 2e-6 && wg <= 1e-5 ? "OK" : "TOL"));
      }
      res::ResultMsg msg;
      memset(&msg, 0, sizeof(msg));
      msg.magic = res::kMagic;
      msg.version = res::kVer;
      msg.header_size = (uint16_t)offsetof(res::ResultMsg, det);
      msg.seq = f_seq[j];
      // acquire 墙钟, 不用 manifest group_ts_ns (nuscenes 采集纪元, 与
      // now 相减是 8 年, age 恒钳 65535); 评估口径仍走 f_ts
      msg.ts_capture_ns = f_acq_ns[j];
      msg.frame_id = (uint32_t)j;
      // 打包: scene 高 24b; 低 8b = 源状态位重映射 — bit0 source_ok,
      // bit1..6 cam[0..5] ok (原 flags bits 8..13), bit7 备用
      msg.scene_flags = (f_scene[j] << 8) | (f_flags[j] & 1u) |
                        ((f_flags[j] >> 7) & 0x7Eu);
      msg.config_hash = cfg_hash;
      snprintf(msg.plugin_path, res::kPluginPathMax, "%s", plugin_so);
      msg.pre_ms = pre_ms;
      msg.infer_ms = inf_ms;
      msg.post_ms = post_ms;
      msg.e2e_ms = gpu_ms;
      msg.n_det = (uint32_t)nd;
      msg.n_map = (uint32_t)nm;
      for (int i = 0; i < nd; ++i) {
        res::DetBox& b = msg.det[i];
        b.score = dets[i].score;
        b.label = dets[i].label;
        b.x = dets[i].x; b.y = dets[i].y; b.z = dets[i].z;
        b.w = dets[i].w; b.l = dets[i].l; b.h = dets[i].h;
        b.yaw = dets[i].yaw; b.vx = dets[i].vx; b.vy = dets[i].vy;
        b.id = dets[i].id;
      }
      for (int i = 0; i < nm; ++i) {
        res::MapVec& b = msg.map[i];
        b.score = maps[i].score;
        b.label = maps[i].label;
        memcpy(b.pts, maps[i].pts, sizeof(b.pts));
      }
      if (use_mp) {
        // M6b: v2 motion/plan 段 = e_mp 原始输出直拷 + final_plan 便捷解码
        for (auto* b : outs_mp) {
          if (b->name == "motion_cls")
            memcpy(msg.motion_cls, b->host[p], res::kMotClsLen * 4);
          else if (b->name == "motion_reg")
            memcpy(msg.motion_reg, b->host[p], res::kMotRegLen * 4);
          else if (b->name == "plan_cls")
            memcpy(msg.plan_cls, b->host[p], res::kPlanClsLen * 4);
          else if (b->name == "plan_reg")
            memcpy(msg.plan_reg, b->host[p], res::kPlanRegLen * 4);
          else if (b->name == "plan_status")
            memcpy(msg.plan_status, b->host[p], res::kPlanStatusLen * 4);
        }
        int best = plan_cmd * 6;
        float bv = msg.plan_cls[best];
        for (int m = 1; m < 6; ++m)
          if (msg.plan_cls[plan_cmd * 6 + m] > bv) {
            bv = msg.plan_cls[plan_cmd * 6 + m];
            best = plan_cmd * 6 + m;
          }
        memcpy(msg.final_plan, msg.plan_reg + best * res::kPlanPts * 2,
               res::kPlanPts * 2 * 4);
        msg.t_mp = mp_ms;
        msg.cmd = (uint32_t)plan_cmd;
      }
      // ---- B1: 运行时异常探测 (宿主侧检查; 状态 absmax 见提交路径) ----
      int hits = 0;
      if (saf_cfg.en) {
        if (can_decode) {
          // 原始张量扫描只在 host 有数据时可行 (GPU 后处理 + no_dump 时源
          // 不落地); NaN 经 decode 传导到 score, 由 DetOut 有限性检查兜住
          if (!pp_gpu || !no_dump) {
            hits |= saf::scan_nonfinite((const float*)b_det_cls->host[p],
                                        b_det_cls->bytes / 4);
            hits |= saf::scan_nonfinite((const float*)b_det_bbox->host[p],
                                        b_det_bbox->bytes / 4);
          }
          // 检出合理性 (DetOut 是 struct 数组, 不能按平铺 float 扫)
          for (int i = 0; i < nd && !(hits & (saf::kHitRange | saf::kHitNan));
               ++i) {
            if (!std::isfinite(dets[i].score) || !std::isfinite(dets[i].x) ||
                !std::isfinite(dets[i].y) ||
                !std::isfinite(dets[i].w) || !std::isfinite(dets[i].l) ||
                !std::isfinite(dets[i].h)) {
              hits |= saf::kHitNan;
            } else if (fabsf(dets[i].x) > 100.f || fabsf(dets[i].y) > 100.f ||
                       dets[i].w <= 0.f || dets[i].w > 20.f ||
                       dets[i].l <= 0.f || dets[i].l > 20.f ||
                       dets[i].h <= 0.f || dets[i].h > 20.f) {
              hits |= saf::kHitRange;
            }
          }
          hits |= safety.check_ndet(nd);
        }
        if (use_mp) {
          for (auto* b : outs_mp) {
            if (b->name == "motion_reg" || b->name == "plan_reg" ||
                b->name == "plan_status")
              hits |= saf::scan_nonfinite((const float*)b->host[p],
                                          b->bytes / 4);
          }
          // plan 运动学检查只对置信模式 (conf≥0.5) 生效 —— 低置信 argmax
          // 的 plan_reg 是噪声不是发散 (板端实测误报根因: conf=0 帧姿态
          // 超界属正常分布, 曾致复位误报→LATCH 误熔断)
          int best = plan_cmd * 6;
          float bv = msg.plan_cls[best];
          for (int m2 = 1; m2 < 6; ++m2)
            if (msg.plan_cls[plan_cmd * 6 + m2] > bv)
              bv = msg.plan_cls[plan_cmd * 6 + m2];
          if (bv >= 0.5f) {
            float wa = 0, wk = 0;
            hits |= saf::check_plan((const float*)msg.final_plan,
                                    res::kPlanPts, 0.5f, &wa, &wk);
            plan_worst_a = wa;
            plan_worst_k = wk;
          }
        }
        float am = h_saf[p] ? saf::int_as_float(((int*)h_saf[p])[0]) : 0.f;
        if (std::isnan(am) || std::isinf(am) || am > saf_cfg.absmax)
          hits |= saf::kHitState;
      }
      saf::Verdict vd = safety.frame(hits, watch_now_ms());
      if (vd.latch) {
        // 60s 窗复位超阈 → LATCH (M10: 发布块提取为 latch_exit 复用;
        // systemd 拉起 → 自检 → 正常; 120s 内再 latch 由 StartLimit
        // 熔断转人工)
        fprintf(stderr,
                "safety: LATCH resets=%u>%d in window at seq=%lu hits=%s\n",
                safety.resets_60s, saf_cfg.latch_n,
                (unsigned long)f_seq[j], saf::hit_name(hits));
        latch_exit((uint8_t)vd.reason, "resets_window");
      }
      if (vd.do_reset) {
        // 模板复位 (eng_stream 异步 D2D, 排在已提交工作之后自然定序):
        // 流水线深 2 → 脏状态还会喂最多 2 帧 (各自被探测+计数), 之后干净
        for (size_t i = 0; i < states.size(); ++i)
          cudaMemcpyAsync(states[i].in->dev[0], d_rst[i], states[i].in->bytes,
                          cudaMemcpyDeviceToDevice, eng_stream);
        for (size_t i = 0; i < mstates.size(); ++i)
          cudaMemcpyAsync(mstates[i].in->dev[0], d_mrst[i],
                          mstates[i].in->bytes, cudaMemcpyDeviceToDevice,
                          eng_stream);
        printf("safety: RESET seq=%lu hits=%s nan=%u div=%u win60s=%u "
               "plan_a=%.1f plan_k=%.2f\n",
               (unsigned long)f_seq[j], saf::hit_name(hits), safety.nan_hits,
               safety.div_hits, safety.resets_60s, plan_worst_a,
               plan_worst_k);
      }
      msg.crc = res::msg_crc(msg, crc32);
      // ---- v3 fail-visible (M-PROD B): 处置状态 + 健康计数照实填.
      // age = 发布时刻 - 捕获时刻 (CLOCK_REALTIME, acquire 同源).
      msg.status = selftest_fail_pub
                       ? (uint8_t)res::kStatusSelftestFail
                       : (vd.do_reset ? (uint8_t)res::kStatusDegReset
                                      : (uint8_t)res::kStatusNominal);
      msg.reason = vd.do_reset ? (uint8_t)vd.reason : res::kReasonNone;
      msg.wd_stage = (uint8_t)watch_cur_stage();
      msg.last_valid_seq = (uint32_t)f_seq[j];
      // 健康计数照实填 (信箱可见的累计值; 此前漏填 → v3 恒 0, FTB2 暴露)
      msg.resets_60s = (uint16_t)safety.resets_60s;
      msg.nan_hits = safety.nan_hits;
      msg.div_hits = safety.div_hits;
      int64_t age_ms = (now_real_ns() - msg.ts_capture_ns) / 1000000;
      msg.frame_age_ms = (uint16_t)(age_ms < 0 ? 0
                                    : (age_ms > 65535 ? 65535 : age_ms));
      mailbox->publish(msg);
      if (msg.status == res::kStatusNominal) {
        last_valid_msg = msg;
        have_valid = true;
      }
      double t_d1 = now_ns();
      if (fjson) {
        fprintf(fjson,
                "{\"seq\":%lu,\"frame_id\":%ld,\"ts_capture_ns\":%lld,"
                "\"scene\":%u,\"flags\":%u,\"config_hash\":\"%016llx\","
                "\"plugin\":\"%s\",\"pre_ms\":%.3f,\"infer_ms\":%.3f,"
                "\"post_ms\":%.3f,\"e2e_ms\":%.3f,\"n_det\":%d,\"n_map\":%d,"
                "\"det\":[",
                (unsigned long)msg.seq, j, (long long)msg.ts_capture_ns,
                f_scene[j], f_flags[j], (unsigned long long)cfg_hash,
                plugin_so, pre_ms, inf_ms, post_ms, gpu_ms, nd, nm);
        for (int i = 0; i < nd; ++i)
          fprintf(fjson,
                  "%s[%.6f,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
                  "%d]", i ? "," : "", dets[i].score, dets[i].label,
                  dets[i].x, dets[i].y, dets[i].z, dets[i].w, dets[i].l,
                  dets[i].h, dets[i].yaw, dets[i].vx, dets[i].vy, dets[i].id);
        fprintf(fjson, "],\"map\":[");
        for (int i = 0; i < nm; ++i) {
          fprintf(fjson, "%s[%.6f,%d,[", i ? "," : "", maps[i].score,
                  maps[i].label);
          for (int q = 0; q < post::kMapPts; ++q)
            fprintf(fjson, "%s[%.6f,%.6f]", q ? "," : "", maps[i].pts[q][0],
                    maps[i].pts[q][1]);
          fprintf(fjson, "]]");
        }
        fprintf(fjson, "]}\n");
      }
      stat_feed(s_dec, (t_d1 - t_d0) / 1e6);
      if (fjson) stat_feed(s_json, (now_ns() - t_d1) / 1e6);
    }
    // ready-post 同步完成 - acquire 返回 = 真实服务延迟; 等源在 acq_ms 单列.
    double svc_ms = t_acq[j] > 0 ? (ready - t_acq[j]) / 1e6 : 0;
    if (flog) {
      // Phase C 扩列: gpu_temp_c/cpu_temp_c/sm_clock_mhz (1Hz 缓存值,
      // 读不到 = n/a; 采样与温度源见 telemetry_start)
      auto na = [](int v, char* b) {
        if (v < 0) return "n/a";
        snprintf(b, 16, "%d", v);
        return (const char*)b;
      };
      char t1[16], t2[16], t3[16];
      fprintf(flog,
              "%ld\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.0f\t%.3f\t%.3f\t"
              "%.3f\t%s\t%s\t%s\t%llu\t%llu\n",
              j, pre_ms, inf_ms, post_ms, gpu_ms, svc_ms, acq_ms_v[j], ready,
              b2_ms, hd_ms, mp_ms, na(g_gpu_temp.load(), t1),
              na(g_cpu_temp.load(), t2), na(g_clk_mhz.load(), t3),
              s_skip_lag, s_skip_wd);
    }
    stat_feed(s_pre, pre_ms);
    stat_feed(s_inf, inf_ms);
    stat_feed(s_post, post_ms);
    stat_feed(s_svc, gpu_ms);  // 事件链 e2e = 真实服务延迟 (不受收割节奏影响)
    if (use_hd) stat_feed(s_b2, b2_ms);
    stat_feed(s_hdms, hd_ms);
    if (use_mp) stat_feed(s_mp, mp_ms);
    done = j + 1;
  };

  bool abort_run = false;
  printf("modelnode: harvest=adaptive (source_paced when acq > gpu_chain + 5ms)\n");
  while (!g_stop && submitted < n_frames && !abort_run) {
    long k = submitted;
    // 完成帧 + fence 归还放在 acquire 之前. 5fps 源节拍 (acq ~200ms) 远大于
    // GPU 链 (~44ms) 时提前收割 k-1: 帧提交后 ~44ms 即发布, 不再白等一个
    // 源周期; 饱和 (acq≈0) 时保持 k-2 两帧流水, 避免收割阻塞吃掉吞吐.
    // 判据 = 上一拍 acquire 等待 > 最近 GPU 链 + 5ms, 只有源足够慢才提前.
    bool source_paced = (k >= 1 && acq_ms_v[k - 1] > last_gpu_ms + 5.0);
    long harvest_to = source_paced ? k : k - 1;
    while (done < harvest_to) complete_frame(done);
    while (!relq.empty() &&
           cudaEventQuery(relq.front().second) == cudaSuccess) {
      bus->release(&relq.front().first);
      relq.pop_front();
    }
    double t0 = now_ns();
    FrameView v;
    int nto = 0;
    bool got = false;
    watch_touch(kWsAcq);
    int ring_resets = 0;
    while (!g_stop) {
      if (bus->acquire(cid, last_seq, &v, 2000) == 0) { got = true; break; }
      // M10 skip-lag: 发布端 --fresh 重置过环 (latest_seq 倒回) → 重同步到
      // 当前最新 (last-is-best), 不算超时次数. 限 120 次 (4min) 防永久空转.
      if (skip_lag) {
        uint64_t ls = bus->meta()->latest_seq.load();
        if (ls > 0 && ls < last_seq) {
          if (++ring_resets > 120) {
            fprintf(stderr, "modelnode: ring reset x120, give up\n");
            // 终审 I4: 常驻下放弃 = 源不可用, 必须走 exit20 让 systemd
            // 重启 (rc0 会被视为成功停机, 发布端恢复后无人接链)
            abort_run = true;
            break;
          }
          fprintf(stderr,
                  "SKIP ring reset latest=%lu last_seq=%lu → resync\n",
                  (unsigned long)ls, (unsigned long)last_seq);
          // 终审 M4: last_seq=ls-1 → 立即消费现存最新帧 ls (真 last-is-
          // best); 原写法 last_seq=ls 会白丢 ls 等下一帧
          last_seq = ls - 1;  // 下一次 acquire 取 seq=ls 本身
          continue;
        }
      }
      if (++nto > 30) {
        fprintf(stderr, "modelnode: source exhausted at n=%ld\n", submitted);
        abort_run = true;
        break;
      }
      if (nto % 10 == 1)
        fprintf(stderr, "modelnode: acquire timeout (n=%ld)\n", submitted);
    }
    if (!got) break;
    double acq_ms = (now_ns() - t0) / 1e6;
    last_seq = v.meta.seq;
    watch_seq(v.meta.seq);
    if (v.meta.seq != seq_base + (uint64_t)(submitted + 1)) {
      if (submitted == 0 && v.meta.seq > 1) {
        // 服务重启重同步: unit 不带 --fresh, 环持久化 seq 单调, 中途接入
        // 从当前 seq 续跑 (精度在下一场景边界自然刷新, 见 spec §5 A3)
        printf("modelnode: resync at seq %lu (mid-stream attach)\n",
               (unsigned long)v.meta.seq);
        seq_base = v.meta.seq - 1;
      } else if (skip_lag) {
        // M10 生产跳序: 消费不过来 = 丢最老的, 处理最新 (last-is-best).
        // manifest 配对跟 seq 走 (mki=(seq-1)%nman), 跳序不影响配对;
        // 场景边界判定只比较已处理帧的 cur_scene, 边界帧被跳过后下一
        // 处理帧 fm.scene != cur_scene 仍触发 identity+dt=0.5 复位.
        uint64_t expect = seq_base + (uint64_t)(submitted + 1);
        if (v.meta.seq > expect) {
          s_skip_lag += v.meta.seq - expect;
          fprintf(stderr,
                  "SKIP lag got=%lu expect=%lu skipped=%llu total=%llu\n",
                  (unsigned long)v.meta.seq, (unsigned long)expect,
                  (unsigned long long)(v.meta.seq - expect), s_skip_lag);
          // 终审 I1: 基线重滚到本帧 — 否则 expect 恒差 gap, 后续每帧都
          // 重入 skip 分支 (计数按帧倍增、SKIP 行每帧刷; FT2 实测 11 行
          // 全是 skipped=28 即此症)
          seq_base = v.meta.seq - (uint64_t)(submitted + 1);
        } else {
          // seq 回退 = 发布端重启过 (环被 --fresh 重建): 重新对齐基线,
          // 与 submitted==0 的 resync 同口径, 不计跳序
          fprintf(stderr, "SKIP rewind got=%lu expect=%lu → resync\n",
                  (unsigned long)v.meta.seq, (unsigned long)expect);
          // 终审 I1: rebase 公式对任意 submitted 成立 (原 `v.seq-1` 只对
          // submitted==0 正确, mid-run rewind 会每帧重入本分支)
          seq_base = v.meta.seq - (uint64_t)(submitted + 1);
        }
      } else {
        fatal_exit(12, "run", "seq misalign got %lu expect %lu",
                   (unsigned long)v.meta.seq,
                   (unsigned long)(seq_base + submitted + 1));
      }
    }
    // 真实服务起点 = acquire 返回 (旧口径用 t0=acquire 前, svc 含 ~200ms
    // 等源时间). acq_ms_v 单独记等待, 两者相加才是旧的 svc 口径.
    t_acq[k] = now_ns();
    acq_ms_v[k] = acq_ms;
    f_seq[k] = v.meta.seq;
    f_ts[k] = v.meta.group_ts_ns;
    f_acq_ns[k] = now_real_ns();  // 场景进入节点时刻 (age 语义: 消费方
                                  // now-ts_capture 覆盖处理+重启间隙旧化)
    f_scene[k] = v.meta.scene_id;
    f_flags[k] = v.meta.flags;
    int p = (int)(k & 1);
    // manifest 配对跟 seq 走: filesrc 从 seq=1 起按 seq s 携带 manifest[(s-1)%nman]
    // (含 --loop 回绕)。中途接入 (resync) 时 k 与 seq 不再同步, k%nman 会
    // 配错帧, seq 配对在任何接入时机都精确。
    long mki = (long)((v.meta.seq - 1) % (uint64_t)nman);
    const FrameMetaV2& fm = man.frames[mki];

    // 场景边界/首帧: 首帧零状态已在循环前完成; 边界与链路二口径一致 ——
    // 只重置 t_matrix(identity)+dt(0.5), 实例状态跨场景保留
    // (cur_scene 折算在下方与 prev_* 同点落账)
    bool reset = !have_prev || fm.scene != cur_scene;
    if (fm.scene != cur_scene && have_prev)
      printf("modelnode: scene %u -> %u at frame %ld (tmat=identity,"
             " dt=0.5, 状态保留)\n", cur_scene, fm.scene, k);
    float dt = reset ? 0.5f : (float)((double)(fm.ts_ns - prev_ts) / 1e9);
    if (!reset && (dt > 2.0f || dt < 0.0f)) {
      // M10 终审 I2: 场景内跳序后原始 dt 可达秒级 — 离线链契约
      // (tools/test_trt.py) 对 dt>2.0/dt<0 帧清状态; 节点同口径按边界
      // 复位, 不把多秒级 dt 喂进时序递归 (5fps=0.2s/30fps=0.033s 健康节
      // 拍不触发; 跨场景跳序已被上方 reset 兜住)
      fprintf(stderr, "modelnode: dt=%.3f out of contract at frame %ld "
              "→ reset (tmat=identity, dt=0.5)\n", dt, k);
      reset = true;
      dt = 0.5f;
    }

    // P2 + t_matrix + dt (host, double)
    float proj[96];
    make_projection(man, (int)mki, proj);
    float tmat[16];
    if (reset) {
      for (int i = 0; i < 16; ++i) tmat[i] = i % 5 == 0 ? 1.f : 0.f;
    } else {
      double inv[16], t[16];
      mat4_inv(&fm.l2g[0], inv);
      mat4_mul(inv, prev_l2g, t);
      for (int i = 0; i < 16; ++i) tmat[i] = (float)t[i];
    }
    // M10 终审 I3: 参考系折算与引擎状态推进点对齐 — A 点弃帧时引擎状态
    // 停 k-1 (hd 未提交), 折算须回滚; B/C/D 点 hd 已提交, 状态到 k, 保持
    // 折算 (save_* 只服务 A 点回滚).
    // 修: save 原为 float[16] — 保存把 double 位模式按 float 截断成垃圾,
    // 恢复(2015)还从 64B 数组越界读 128B (fortify 警告) → A 点弃帧回滚后
    // prev_l2g 全错、下一帧 tmat 毒化. 改 double[16] 位级原样存取.
    double save_l2g[16];
    memcpy(save_l2g, prev_l2g, sizeof(save_l2g));
    double save_ts = prev_ts;
    bool save_hp = have_prev;
    uint32_t save_scene = cur_scene;
    memcpy(prev_l2g, &fm.l2g[0], sizeof(prev_l2g));
    prev_ts = fm.ts_ns;
    have_prev = true;
    cur_scene = fm.scene;

    // ---- pre submit (异步) ----
    // 该 parity 的 host 暂存上一次使用是 k-2 帧: 等那次 H2D 真正执行完
    // 才允许覆写 pinned 源 (正常远早于此就完成, 这里只是正确性兜底)
    watch_touch(kWsPre);
    watch_maybe_stall(kWsPre, k);
    watch_maybe_hang(kWsPre, k);
    int64_t wpre0 = watch_now_ms();
    if (k >= 2) cudaEventSynchronize(ev_preB[p]);
    // 设防段只盖 GPU 同步; 之后的 pinned 拷贝/读图是 IO (不设防)
    watch_record(kWsPre, (double)(watch_now_ms() - wpre0));
    watch_touch(kWsIo);
    memcpy(h_proj[p], proj, 96 * 4);
    memcpy(h_tmat[p], tmat, 16 * 4);
    memcpy(h_dt[p], &dt, 4);
    cudaEventRecord(ev_preA[p], pre_stream);
    cudaMemcpyAsync(d_proj[p], h_proj[p], 96 * 4, cudaMemcpyHostToDevice,
                    pre_stream);
    cudaMemcpyAsync(d_tmat[p], h_tmat[p], 16 * 4, cudaMemcpyHostToDevice,
                    pre_stream);
    cudaMemcpyAsync(d_dt[p], h_dt[p], 4, cudaMemcpyHostToDevice, pre_stream);
    if (img_from) {
      // 隔离模式: 跳过前处理直接 H2D 链路二 img. 参数形态:
      //  a) 目录根 → <root>/in_XX/img.bin 逐帧取图 (推荐, 命令行无 %);
      //  b) 含 '%' 的逐帧模板; c) 具体文件 → 每帧复用同一 img.
      static std::vector<char> refimg[kPar];
      char pfb[512];
      struct stat st0;
      if (strchr(img_from, '%')) {
        snprintf(pfb, sizeof(pfb), img_from, (int)(k % nman));
      } else if (stat(img_from, &st0) == 0 && S_ISDIR(st0.st_mode)) {
        snprintf(pfb, sizeof(pfb), "%s/in_%02ld/img.bin", img_from,
                 k % nman);
      } else {
        snprintf(pfb, sizeof(pfb), "%s", img_from);
      }
      FILE* g = fopen(pfb, "rb");
      if (!g) fatal_exit(10, "run", "open %s", pfb);
      fseek(g, 0, SEEK_END);
      long n = ftell(g);
      fseek(g, 0, SEEK_SET);
      refimg[p].resize(n);
      if (fread(refimg[p].data(), 1, n, g) != (size_t)n)
        fatal_exit(10, "run", "short read %s", pfb);
      fclose(g);
      if (k == 0)
        printf("modelnode: img-from %s (%ld bytes)\n", pfb, n);
      cudaMemcpyAsync(d_img[p], refimg[p].data(), refimg[p].size(),
                      cudaMemcpyHostToDevice, pre_stream);
    } else {
      // M8: --dma 时读设备池槽 (fd 导入的设备指针), 否则读 mapped-shm
      const uint8_t* slot_dev =
          use_dma ? dma_dev[v.slot_idx]
                  : dev_base + (v.cam[0] - (const uint8_t*)bus->base());
      pre.run(slot_dev, rm->cam_bytes, d_img[p], pre_stream);
    }
    cudaEventRecord(ev_preB[p], pre_stream);
    relq.push_back({v, ev_preB[p]});  // fence: 前处理完成才还槽
    bus->heartbeat(cid);

    if (dump_img_n > 0 && k < dump_img_n) {
      cudaStreamSynchronize(pre_stream);
      std::vector<float> ih(pre.out_bytes() / 4);
      cudaMemcpy(ih.data(), d_img[p], pre.out_bytes(), cudaMemcpyDeviceToHost);
      char pf[512];
      snprintf(pf, sizeof(pf), "%s/img_%02ld.bin", out_dir.c_str(), k);
      FILE* g = fopen(pf, "wb");
      fwrite(ih.data(), 4, ih.size(), g);
      fclose(g);
      char xf[512];
      snprintf(xf, sizeof(xf), "%s/in_%02ld.bin", out_dir.c_str(), k);
      g = fopen(xf, "wb");
      fwrite(proj, 4, 96, g);
      fwrite(tmat, 4, 16, g);
      fwrite(&dt, 4, 1, g);
      fclose(g);
    }

    // ---- infer submit (异步; 等前处理 + 等 parity 的输出 D2H 完成) ----
    // M7a 双流 (--dual): bb2 走 B 流 (eng_streamB), hd+mp 留 H 流
    // (eng_stream). 事件定序:
    //   B 流: 等 preproc 完成 (ev_preB) + 边界槽 p 上一读方 (k-2 帧) 输出
    //         D2H 完成 (ev_post, 防覆写仍在读的 col_feats) → bb2 → ev_b2.
    //   H 流: 等输出槽复用守卫 (ev_post) + 跨流 ev_b2 (col_feats 就绪) →
    //         hd → 感知状态反馈 → mp → ev_inf1.
    // 逐帧交错后 GPU 侧自然重叠: bb2(k+1) ∥ hd(k)+mp(k), 帧周期
    // ≈ max(bb2, hd+mp). 非双流路径与 M5 单流事件序完全一致.
    cudaStream_t sB = dual ? eng_streamB : eng_stream;
    // M10 tier1 排干点 A (pre 末): v 已入 relq (fence 定序归还), 弃帧不
    // 直接 release; 本帧 preproc 输出无人读, k+2 同 parity 前有 ev_preB 守卫.
    // hd 未提交 → 引擎状态停 k-1: 参考系折算回滚 (终审 I3)
    if (watch_abandon_take()) {
      memcpy(prev_l2g, save_l2g, sizeof(prev_l2g));
      prev_ts = save_ts;
      have_prev = save_hp;
      cur_scene = save_scene;
      f_void[k] = 1;
      ++s_skip_wd;
      fprintf(stderr, "watch: frame abandoned k=%ld at=pre skip_total=%llu\n",
              k, s_skip_wd);
      skipwd_push(watch_now_ms());
      submitted = k + 1;
      continue;
    }
    watch_touch(kWsBB2);
    watch_maybe_stall(kWsBB2, k);
    watch_maybe_hang(kWsBB2, k);
    cudaStreamWaitEvent(sB, ev_preB[p], 0);
    cudaStreamWaitEvent(sB, ev_post[p], 0);  // 槽 p 复用守卫 (B=边界, H=输出)
    cudaEventRecord(ev_inf0[p], sB);
    bool ok = true;
    if (use_hd) {
      // M5: bb2 → (事件) → hd+感知反馈, 分段计时
      if (use_graph) ok = cudaGraphLaunch(gB[p], sB) == cudaSuccess;
      else ok = ctxBB[p]->enqueueV3(sB);
      cudaEventRecord(ev_b2[p], sB);
      watch_touch(kWsHD);
      watch_maybe_stall(kWsHD, k);
      watch_maybe_hang(kWsHD, k);
      if (ok) {
        cudaStreamWaitEvent(eng_stream, ev_post[p], 0);  // out[p] 复用守卫
        cudaStreamWaitEvent(eng_stream, dual ? ev_b2[p] : ev_preB[p], 0);
        if (use_graph) ok = cudaGraphLaunch(gH[p], eng_stream) == cudaSuccess;
        else {
          ok = ctx[p]->enqueueV3(eng_stream);
          if (ok)
            for (auto& st : states)
              cudaMemcpyAsync(st.in->dev[0], st.out->dev[p], st.in->bytes,
                              cudaMemcpyDeviceToDevice, eng_stream);
          if (ok && pp_gpu)
            pp::pp_decode(ppw, p, (const float*)b_det_cls->dev[p],
                          (const float*)b_det_q->dev[p],
                          (const float*)b_det_bbox->dev[p],
                          (const int32_t*)b_det_id->dev[p],
                          (const float*)b_map_cls->dev[p],
                          (const float*)b_map_pts->dev[p], det_topk, det_thr,
                          map_thr, eng_stream);
        }
      }
    } else {
      cudaStreamWaitEvent(eng_stream, ev_post[p], 0);
      if (use_graph) ok = cudaGraphLaunch(gB[p], eng_stream) == cudaSuccess;
      else {
        ok = ctx[p]->enqueueV3(eng_stream);
        if (ok)
          for (auto& st : states)
            cudaMemcpyAsync(st.in->dev[0], st.out->dev[p], st.in->bytes,
                            cudaMemcpyDeviceToDevice, eng_stream);
        if (ok && pp_gpu)
          pp::pp_decode(ppw, p, (const float*)b_det_cls->dev[p],
                        (const float*)b_det_q->dev[p],
                        (const float*)b_det_bbox->dev[p],
                        (const int32_t*)b_det_id->dev[p],
                        (const float*)b_map_cls->dev[p],
                        (const float*)b_map_pts->dev[p], det_topk, det_thr,
                        map_thr, eng_stream);
      }
      cudaEventRecord(ev_b2[p], eng_stream);  // 单引擎: b2 段记 0, 段时在 hd
    }
    // M10 tier1 排干点 B (bb2 末): bb2+hd(含状态反馈 D2D) 均已提交(异步),
    // 状态将推进到 k → 折算保持 (与 C 同口径, 终审 I3/M1); 输出无人读
    // (col_feats[p] 由 k+2 的 ev_post 守卫覆写); 检查点在设防段返回后,
    // 无 parity 竞态. mp 段被跳过 → 边界帧在此弃掉须补发 mp 清零
    if (watch_abandon_take()) {
      f_void[k] = 1;
      ++s_skip_wd;
      fprintf(stderr, "watch: frame abandoned k=%ld at=bb2 skip_total=%llu\n",
              k, s_skip_wd);
      skipwd_push(watch_now_ms());
      if (reset && use_mp && ok) {
        for (size_t si = 0; si < mstates.size(); ++si)
          cudaMemcpyAsync(mstates[si].in->dev[0], d_mrst[si],
                          mstates[si].in->bytes, cudaMemcpyDeviceToDevice,
                          eng_stream);
      }
      submitted = k + 1;
      continue;
    }
    cudaEventRecord(ev_hd[p], eng_stream);
    // M10 tier1 排干点 C (hd 末): hd 已提交 → det/map 状态已被本帧推进,
    // 这是弃帧语义的可接受代价 (递归链少一帧输出, 状态值仍是真实计算);
    // 折算保持. mp 段被跳过 → 边界帧在此弃掉须补发 mp 清零 (cur_scene 已
    // 折算, k+1 reset=false 不能再靠它清)
    if (watch_abandon_take()) {
      f_void[k] = 1;
      ++s_skip_wd;
      fprintf(stderr, "watch: frame abandoned k=%ld at=hd skip_total=%llu\n",
              k, s_skip_wd);
      skipwd_push(watch_now_ms());
      if (reset && use_mp && ok) {
        for (size_t si = 0; si < mstates.size(); ++si)
          cudaMemcpyAsync(mstates[si].in->dev[0], d_mrst[si],
                          mstates[si].in->bytes, cudaMemcpyDeviceToDevice,
                          eng_stream);
      }
      submitted = k + 1;
      continue;
    }
    if (ok && use_mp) {
      // M6a: 场景首帧 mp 状态全清零 (模板 D2D, 同流定序), 再逐帧重绑+推理
      watch_touch(kWsMP);
      watch_maybe_stall(kWsMP, k);
      watch_maybe_hang(kWsMP, k);
      if (reset) {
        for (size_t si = 0; si < mstates.size(); ++si)
          cudaMemcpyAsync(mstates[si].in->dev[0], d_mrst[si],
                          mstates[si].in->bytes, cudaMemcpyDeviceToDevice,
                          eng_stream);
      }
      // B1 测试钩子 SP_INJECT_NAN: 第 n 帧往 mp 状态注入 NaN (可配周期,
      // 触发 LATCH→exit14 路径); 默认关.
      if (saf_cfg.en && inject_n >= 0 && k >= inject_n &&
          (inject_period <= 0 || (k - inject_n) % inject_period == 0)) {
        for (auto& st : mstates)
          if (st.in->dt == nvinfer1::DataType::kFLOAT) {
            long cap = (long)(st.in->bytes / 4);
            saf::inject_nan_async((float*)st.in->dev[0],
                                  (int)(cap < 1024 ? cap : 1024), eng_stream);
          }
        if (k == inject_n)
          printf("modelnode: TEST inject NaN into mp states at frame %ld\n",
                 k);
      }
      ok = mp_bind_all(p) && ctxM->enqueueV3(eng_stream);
      if (ok)
        for (auto& st : mstates)
          cudaMemcpyAsync(st.in->dev[0], st.out->dev[p], st.in->bytes,
                          cudaMemcpyDeviceToDevice, eng_stream);
    }
    if (!ok) {
      fatal_exit(12, "run", "enqueue FAILED at frame %ld", k);
    }
    // B1: 状态发散探测 —— 反馈后的全部 f32 状态做设备侧 absmax (NaN→inf),
    // 单标量 D2H; 与后续 D2H/post 同流定序, complete_frame 读时必就绪.
    if (saf_cfg.en) {
      saf::absmax_zero_async(d_saf[p], eng_stream);
      for (auto& st : states)
        if (st.in->dt == nvinfer1::DataType::kFLOAT)
          saf::absmax_async((const float*)st.in->dev[0], st.in->bytes / 4,
                            d_saf[p], eng_stream);
      for (auto& st : mstates)
        if (st.in->dt == nvinfer1::DataType::kFLOAT)
          saf::absmax_async((const float*)st.in->dev[0], st.in->bytes / 4,
                            d_saf[p], eng_stream);
      cudaMemcpyAsync(h_saf[p], d_saf[p], 4, cudaMemcpyDeviceToHost,
                      eng_stream);
    }
    cudaEventRecord(ev_inf1[p], eng_stream);

    // ---- post submit (异步) ----
    // D2H 分层: GPU 后处理时只搬解码结果 (~64KB: det 300 + map 300 + 计数),
    // 否则 decode 源(6)+mp 输出(5) 每帧必搬 —— 生产 --no-dump 的信箱发布
    // 依赖它们 (此前全量 D2H 包在 !no_dump 里, 生产 decode 读的是从未写入
    // 的 pinned 缓冲, 信箱 det/map/motion/plan 内容恒零); dump-only 张量
    // 只在落盘模式搬. --parity 时 6 张源也要 (CPU 复算对拍).
    watch_touch(kWsPost);
    cudaStreamWaitEvent(post_stream, ev_inf1[p], 0);
    if (pp_gpu) {
      cudaMemcpyAsync(ppw.h_det[p], ppw.d_det[p],
                      pp::kTopkCap * sizeof(post::DetOut),
                      cudaMemcpyDeviceToHost, post_stream);
      cudaMemcpyAsync(ppw.h_map[p], ppw.d_map[p],
                      pp::kMapCap * sizeof(post::MapOut),
                      cudaMemcpyDeviceToHost, post_stream);
      cudaMemcpyAsync(ppw.h_cnt[p], ppw.d_cnt[p], 8, cudaMemcpyDeviceToHost,
                      post_stream);
      if (pp_parity)
        cudaMemcpyAsync(ppw.h_nout[p], ppw.d_nout[p], pp::kTopkCap * 4,
                        cudaMemcpyDeviceToHost, post_stream);
    }
    if (can_decode && (pp_parity || (!pp_gpu && no_dump))) {
      cudaMemcpyAsync(b_det_cls->host[p], b_det_cls->dev[p],
                      b_det_cls->bytes, cudaMemcpyDeviceToHost, post_stream);
      cudaMemcpyAsync(b_det_q->host[p], b_det_q->dev[p],
                      b_det_q->bytes, cudaMemcpyDeviceToHost, post_stream);
      cudaMemcpyAsync(b_det_bbox->host[p], b_det_bbox->dev[p],
                      b_det_bbox->bytes, cudaMemcpyDeviceToHost, post_stream);
      cudaMemcpyAsync(b_det_id->host[p], b_det_id->dev[p],
                      b_det_id->bytes, cudaMemcpyDeviceToHost, post_stream);
      cudaMemcpyAsync(b_map_cls->host[p], b_map_cls->dev[p],
                      b_map_cls->bytes, cudaMemcpyDeviceToHost, post_stream);
      cudaMemcpyAsync(b_map_pts->host[p], b_map_pts->dev[p],
                      b_map_pts->bytes, cudaMemcpyDeviceToHost, post_stream);
    }
    if (use_mp)
      for (auto* b : outs_mp)
        cudaMemcpyAsync(b->host[p], b->dev[p], b->bytes,
                        cudaMemcpyDeviceToHost, post_stream);
    if (!no_dump)
      for (auto* b : outs)
        cudaMemcpyAsync(b->host[p], b->dev[p], b->bytes,
                        cudaMemcpyDeviceToHost, post_stream);
    cudaEventRecord(ev_post[p], post_stream);

    submitted = k + 1;
    if (serial) {
      // M3 串行模式: 提交后立刻逐段同步 (对照基线, 无重叠)
      cudaStreamSynchronize(pre_stream);
      cudaEventSynchronize(ev_inf1[p]);
      complete_frame(k);
    }
    if (submitted % 40 == 0)
      printf("modelnode: %ld/%ld submitted\n", submitted, n_frames);
  }

  // 收尾: 完成所有已提交未完成的帧
  while (done < submitted && !g_stop) complete_frame(done);
  // fence 清理: 等剩余前处理事件, 归还槽位
  while (!relq.empty()) {
    cudaEventSynchronize(relq.front().second);
    bus->release(&relq.front().first);
    relq.pop_front();
  }
  double span = t_last_ready - t_first_ready;
  double fps = (done > 1 && span > 0) ? (done - 1) * 1e9 / span : 0;
  printf("modelnode: done %ld frames fps=%.2f\n", done, fps);
  auto pp = [](const char* nm, std::vector<double>& v) {
    if (v.empty()) return;
    double sum = 0;
    for (double x : v) sum += x;
    printf("  %-6s p50=%6.2f p90=%6.2f p99=%6.2f mean=%6.2f ms\n", nm,
           pct(v, 0.50), pct(v, 0.90), pct(v, 0.99), sum / v.size());
  };
  pp("pre", s_pre);
  pp("infer", s_inf);
  if (use_hd) pp("bb2", s_b2);
  pp("hd+fb", s_hdms);
  if (use_mp) pp("mp", s_mp);
  pp("post", s_post);
  pp("e2e", s_svc);  // 事件链 acquire→ready (preA 事件起算)
  pp("dec", s_dec);
  pp("json", s_json);
  if (flog) fclose(flog);
  if (fjson) fclose(fjson);
  printf("modelnode: mailbox writes=%lu\n",
         (unsigned long)mailbox->writes());
  if (use_hd)
    for (int p = 0; p < kPar; ++p) ctxBB[p]->destroy();
  if (use_mp) ctxM->destroy();
  ctx[0]->destroy();
  ctx[1]->destroy();
  printf("MODELNODE_DONE\n");
  if (abort_run && loop) {
    // --loop 常驻下源枯竭 = 发布端死亡: 退 20 让 systemd 重启本节点等待
    // 发布端恢复 (Requires 不反向拉活, node 必须自己保持 restart 循环)。
    // 评估/隔离跑是有限帧, 枯竭即正常收尾, 保持 0。
    fprintf(stderr, "modelnode: upstream exhausted in loop mode, exit 20\n");
    return 20;
  }
  return 0;
}
