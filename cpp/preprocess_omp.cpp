// Stage 1 L1 C++ / OpenMP Brain Tumor MRI Preprocessing Benchmark & Equivalence Binary
// Compiler: MinGW-W64 g++ 13.1.0 (-O3 -fopenmp -march=native)
// Supports:
//   --mode e2e_stb       : JPEG decode (stb_image) + contour crop + bilinear resize 224x224 + CHW float32 normalize
//   --mode pure_compute  : Pre-decoded 224x224x3 uint8 RGB buffer + contour crop + resize + CHW float32 normalize
//   --storage ram_cached | os_page_cache | cold_disk (Win32 FILE_FLAG_NO_BUFFERING)
//   --affinity unpinned | p_cores_only (Win32 SetProcessAffinityMask + thread-level P-core pinning for N<=6)
//   --schedule static | dynamic | guided  --chunk <int>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

static constexpr int CROP_SIZE = 224;
static constexpr float CLEAN_MEAN = 0.2515f;
static constexpr float CLEAN_STD = 0.1931f;

struct ImageBlob {
    std::string path;
    std::vector<uint8_t> data;
};

static inline int clamp_int(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline int reflect101(int p, int len) {
    if (len <= 1) return 0;
    while (p < 0 || p >= len) {
        if (p < 0) p = -p;
        if (p >= len) p = 2 * len - 2 - p;
    }
    return p;
}

// Per-thread scratchpad to guarantee zero heap allocation / lock contention inside OpenMP parallel loops
struct ThreadScratch {
    std::vector<uint8_t> gray;
    std::vector<uint8_t> blur_tmp;
    std::vector<uint8_t> blurred;
    std::vector<uint8_t> mask_a;
    std::vector<uint8_t> mask_b;
    std::vector<uint8_t> visited;
    std::vector<int> bfs_queue;
    std::vector<uint8_t> cropped_resized;
    std::vector<float> tensor_chw;

    void ensure(int w, int h) {
        size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
        if (gray.size() < n) {
            gray.resize(n);
            blur_tmp.resize(n);
            blurred.resize(n);
            mask_a.resize(n);
            mask_b.resize(n);
            visited.resize(n);
            bfs_queue.resize(n);
        }
        size_t out_rgb = static_cast<size_t>(CROP_SIZE) * CROP_SIZE * 3;
        if (cropped_resized.size() < out_rgb) {
            cropped_resized.resize(out_rgb);
            tensor_chw.resize(out_rgb);
        }
    }
};

// Pure-compute pipeline matching `src/preprocess.py`:
// RGB(w,h,3) -> Gray -> GaussianBlur(5x5) -> thresh(>15) -> 2x erode(3x3) -> 2x dilate(3x3)
// -> largest 8-connected foreground bbox (>=1% area) -> half-pixel bilinear resize 224x224 -> float32 CHW normalize
static double preprocess_rgb_kernel(
    const uint8_t* rgb,
    int w,
    int h,
    ThreadScratch& sc,
    float* optional_dst_chw
) {
    sc.ensure(w, h);
    const int n_px = w * h;

    // 1. RGB -> Grayscale matching OpenCV BT.601 fixed-point coefficients
    for (int i = 0; i < n_px; ++i) {
        int r = rgb[3 * i + 0];
        int g = rgb[3 * i + 1];
        int b = rgb[3 * i + 2];
        sc.gray[i] = static_cast<uint8_t>((4899 * r + 9617 * g + 1868 * b + 8192) >> 14);
    }

    // 2. Separable 5x5 Binomial Gaussian blur [1, 4, 6, 4, 1] / 16 with BORDER_REFLECT_101
    for (int y = 0; y < h; ++y) {
        const uint8_t* row = sc.gray.data() + y * w;
        uint8_t* dst_row = sc.blur_tmp.data() + y * w;
        for (int x = 0; x < w; ++x) {
            int s = row[reflect101(x - 2, w)]
                  + 4 * row[reflect101(x - 1, w)]
                  + 6 * row[x]
                  + 4 * row[reflect101(x + 1, w)]
                  + row[reflect101(x + 2, w)];
            dst_row[x] = static_cast<uint8_t>((s + 8) >> 4);
        }
    }
    for (int y = 0; y < h; ++y) {
        const uint8_t* r_m2 = sc.blur_tmp.data() + reflect101(y - 2, h) * w;
        const uint8_t* r_m1 = sc.blur_tmp.data() + reflect101(y - 1, h) * w;
        const uint8_t* r_0  = sc.blur_tmp.data() + y * w;
        const uint8_t* r_p1 = sc.blur_tmp.data() + reflect101(y + 1, h) * w;
        const uint8_t* r_p2 = sc.blur_tmp.data() + reflect101(y + 2, h) * w;
        uint8_t* dst_row = sc.blurred.data() + y * w;
        for (int x = 0; x < w; ++x) {
            int s = r_m2[x] + 4 * r_m1[x] + 6 * r_0[x] + 4 * r_p1[x] + r_p2[x];
            dst_row[x] = static_cast<uint8_t>((s + 8) >> 4);
        }
    }

    // 3. Binary threshold > 15
    for (int i = 0; i < n_px; ++i) {
        sc.mask_a[i] = (sc.blurred[i] > 15) ? 255 : 0;
    }

    // 4. 2x Erode (3x3) then 2x Dilate (3x3) with BORDER_REPLICATE
    auto morph_3x3 = [&](const uint8_t* src, uint8_t* dst, bool is_dilate) {
        for (int y = 0; y < h; ++y) {
            int ym1 = clamp_int(y - 1, 0, h - 1);
            int yp1 = clamp_int(y + 1, 0, h - 1);
            const uint8_t* r0 = src + ym1 * w;
            const uint8_t* r1 = src + y * w;
            const uint8_t* r2 = src + yp1 * w;
            uint8_t* out = dst + y * w;
            if (is_dilate) {
                for (int x = 0; x < w; ++x) {
                    int xm1 = clamp_int(x - 1, 0, w - 1);
                    int xp1 = clamp_int(x + 1, 0, w - 1);
                    uint8_t m = r0[xm1] | r0[x] | r0[xp1]
                              | r1[xm1] | r1[x] | r1[xp1]
                              | r2[xm1] | r2[x] | r2[xp1];
                    out[x] = m ? 255 : 0;
                }
            } else {
                for (int x = 0; x < w; ++x) {
                    int xm1 = clamp_int(x - 1, 0, w - 1);
                    int xp1 = clamp_int(x + 1, 0, w - 1);
                    uint8_t m = r0[xm1] & r0[x] & r0[xp1]
                              & r1[xm1] & r1[x] & r1[xp1]
                              & r2[xm1] & r2[x] & r2[xp1];
                    out[x] = m ? 255 : 0;
                }
            }
        }
    };

    morph_3x3(sc.mask_a.data(), sc.mask_b.data(), false); // erode 1
    morph_3x3(sc.mask_b.data(), sc.mask_a.data(), false); // erode 2
    morph_3x3(sc.mask_a.data(), sc.mask_b.data(), true);  // dilate 1
    morph_3x3(sc.mask_b.data(), sc.mask_a.data(), true);  // dilate 2

    // 5. Find largest 8-connected foreground component bounding box
    std::memset(sc.visited.data(), 0, static_cast<size_t>(n_px));
    int best_count = 0;
    int crop_x = 0, crop_y = 0, crop_w = w, crop_h = h;

    for (int i = 0; i < n_px; ++i) {
        if (sc.mask_a[i] == 0 || sc.visited[i]) continue;
        int head = 0, tail = 0;
        sc.bfs_queue[tail++] = i;
        sc.visited[i] = 1;
        int min_x = w, min_y = h, max_x = 0, max_y = 0;
        while (head < tail) {
            int cur = sc.bfs_queue[head++];
            int cy = cur / w;
            int cx = cur - cy * w;
            if (cx < min_x) min_x = cx;
            if (cx > max_x) max_x = cx;
            if (cy < min_y) min_y = cy;
            if (cy > max_y) max_y = cy;

            int y_lo = (cy > 0) ? (cy - 1) : 0;
            int y_hi = (cy + 1 < h) ? (cy + 1) : (h - 1);
            int x_lo = (cx > 0) ? (cx - 1) : 0;
            int x_hi = (cx + 1 < w) ? (cx + 1) : (w - 1);
            for (int ny = y_lo; ny <= y_hi; ++ny) {
                const int row_off = ny * w;
                for (int nx = x_lo; nx <= x_hi; ++nx) {
                    int ni = row_off + nx;
                    if (sc.mask_a[ni] != 0 && !sc.visited[ni]) {
                        sc.visited[ni] = 1;
                        sc.bfs_queue[tail++] = ni;
                    }
                }
            }
        }
        if (tail > best_count) {
            best_count = tail;
            crop_x = min_x;
            crop_y = min_y;
            crop_w = max_x - min_x + 1;
            crop_h = max_y - min_y + 1;
        }
    }

    const double min_area = 0.01 * static_cast<double>(n_px);
    if (static_cast<double>(best_count) < min_area) {
        crop_x = 0;
        crop_y = 0;
        crop_w = w;
        crop_h = h;
    }

    // 6. Resize cropped ROI [crop_x..crop_x+crop_w, crop_y..crop_y+crop_h] to 224x224
    uint8_t* resized = sc.cropped_resized.data();
    if (crop_w == CROP_SIZE && crop_h == CROP_SIZE) {
        for (int dy = 0; dy < CROP_SIZE; ++dy) {
            const uint8_t* src_row = rgb + ((crop_y + dy) * w + crop_x) * 3;
            std::memcpy(resized + dy * CROP_SIZE * 3, src_row, CROP_SIZE * 3);
        }
    } else {
        const float scale_x = static_cast<float>(crop_w) / static_cast<float>(CROP_SIZE);
        const float scale_y = static_cast<float>(crop_h) / static_cast<float>(CROP_SIZE);
        for (int dy = 0; dy < CROP_SIZE; ++dy) {
            float fy = (static_cast<float>(dy) + 0.5f) * scale_y - 0.5f;
            int sy0 = static_cast<int>(std::floor(fy));
            float wy = fy - static_cast<float>(sy0);
            if (sy0 < 0) { sy0 = 0; wy = 0.0f; }
            int sy1 = sy0 + 1;
            if (sy1 >= crop_h) { sy1 = crop_h - 1; sy0 = clamp_int(sy0, 0, crop_h - 1); }

            const uint8_t* row0 = rgb + (crop_y + sy0) * w * 3;
            const uint8_t* row1 = rgb + (crop_y + sy1) * w * 3;

            for (int dx = 0; dx < CROP_SIZE; ++dx) {
                float fx = (static_cast<float>(dx) + 0.5f) * scale_x - 0.5f;
                int sx0 = static_cast<int>(std::floor(fx));
                float wx = fx - static_cast<float>(sx0);
                if (sx0 < 0) { sx0 = 0; wx = 0.0f; }
                int sx1 = sx0 + 1;
                if (sx1 >= crop_w) { sx1 = crop_w - 1; sx0 = clamp_int(sx0, 0, crop_w - 1); }

                const uint8_t* p00 = row0 + (crop_x + sx0) * 3;
                const uint8_t* p01 = row0 + (crop_x + sx1) * 3;
                const uint8_t* p10 = row1 + (crop_x + sx0) * 3;
                const uint8_t* p11 = row1 + (crop_x + sx1) * 3;

                float w00 = (1.0f - wy) * (1.0f - wx);
                float w01 = (1.0f - wy) * wx;
                float w10 = wy * (1.0f - wx);
                float w11 = wy * wx;

                uint8_t* out_px = resized + (dy * CROP_SIZE + dx) * 3;
                for (int c = 0; c < 3; ++c) {
                    float val = w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
                    int iv = static_cast<int>(val + 0.5f);
                    out_px[c] = static_cast<uint8_t>(clamp_int(iv, 0, 255));
                }
            }
        }
    }

    // 7. Normalize to contiguous CHW float32: (x / 255 - CLEAN_MEAN) / CLEAN_STD
    const float scale = 1.0f / (255.0f * CLEAN_STD);
    const float shift = -CLEAN_MEAN / CLEAN_STD;
    float* dst = optional_dst_chw ? optional_dst_chw : sc.tensor_chw.data();
    const int plane = CROP_SIZE * CROP_SIZE;

    double local_sum = 0.0;
    for (int idx = 0; idx < plane; ++idx) {
        float r_f = static_cast<float>(resized[3 * idx + 0]) * scale + shift;
        float g_f = static_cast<float>(resized[3 * idx + 1]) * scale + shift;
        float b_f = static_cast<float>(resized[3 * idx + 2]) * scale + shift;
        dst[0 * plane + idx] = r_f;
        dst[1 * plane + idx] = g_f;
        dst[2 * plane + idx] = b_f;
        local_sum += static_cast<double>(r_f) + static_cast<double>(g_f) + static_cast<double>(b_f);
    }
    return local_sum;
}

static bool read_file_buffered(const std::string& path, std::vector<uint8_t>& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz <= 0) {
        std::fclose(f);
        return false;
    }
    out.resize(static_cast<size_t>(sz));
    size_t rd = std::fread(out.data(), 1, static_cast<size_t>(sz), f);
    std::fclose(f);
    return rd == static_cast<size_t>(sz);
}

static bool read_file_unbuffered_win32(const std::string& path, std::vector<uint8_t>& out) {
    int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wlen <= 0) return false;
    std::wstring wpath(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &wpath[0], wlen);

    HANDLE h = CreateFileW(
        wpath.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_FLAG_NO_BUFFERING | FILE_FLAG_SEQUENTIAL_SCAN,
        nullptr
    );
    if (h == INVALID_HANDLE_VALUE) return false;

    LARGE_INTEGER fsize{};
    if (!GetFileSizeEx(h, &fsize) || fsize.QuadPart <= 0) {
        CloseHandle(h);
        return false;
    }
    size_t exact_len = static_cast<size_t>(fsize.QuadPart);
    size_t aligned_len = ((exact_len + 4095) / 4096) * 4096;
    void* buf = VirtualAlloc(nullptr, aligned_len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!buf) {
        CloseHandle(h);
        return false;
    }
    DWORD bytes_read = 0;
    BOOL ok = ReadFile(h, buf, static_cast<DWORD>(aligned_len), &bytes_read, nullptr);
    if (ok) {
        out.resize(exact_len);
        std::memcpy(out.data(), buf, exact_len);
    }
    VirtualFree(buf, 0, MEM_RELEASE);
    CloseHandle(h);
    return ok != FALSE;
}

static void apply_affinity(const std::string& affinity_mode, int n_threads) {
    DWORD_PTR mask = (static_cast<DWORD_PTR>(1) << 20) - 1; // CPUs 0..19
    if (affinity_mode == "p_cores_only") {
        if (n_threads <= 6) {
            mask = 0x00000555ULL; // Physical P-cores [0, 2, 4, 6, 8, 10]
        } else {
            mask = 0x00000FFFULL; // All P-core logical processors [0..11]
        }
    }
    SetProcessAffinityMask(GetCurrentProcess(), mask);
}

int main(int argc, char** argv) {
    std::string list_file;
    std::string raw_rgb_bin;
    std::string mode = "e2e_stb";          // e2e_stb | pure_compute
    std::string storage = "ram_cached";    // ram_cached | os_page_cache | cold_disk
    std::string affinity = "unpinned";     // unpinned | p_cores_only
    std::string schedule_str = "dynamic";  // static | dynamic | guided
    std::string dump_bin;
    int n_threads = 1;
    int chunk_size = 16;
    int tiles = 1;
    int limit_items = -1;
    int warmup_items = 256;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--list" && i + 1 < argc) list_file = argv[++i];
        else if (a == "--raw-bin" && i + 1 < argc) raw_rgb_bin = argv[++i];
        else if (a == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (a == "--storage" && i + 1 < argc) storage = argv[++i];
        else if (a == "--affinity" && i + 1 < argc) affinity = argv[++i];
        else if (a == "--schedule" && i + 1 < argc) schedule_str = argv[++i];
        else if (a == "--threads" && i + 1 < argc) n_threads = std::atoi(argv[++i]);
        else if (a == "--chunk" && i + 1 < argc) chunk_size = std::atoi(argv[++i]);
        else if (a == "--tiles" && i + 1 < argc) tiles = std::atoi(argv[++i]);
        else if (a == "--limit" && i + 1 < argc) limit_items = std::atoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) warmup_items = std::atoi(argv[++i]);
        else if (a == "--dump-bin" && i + 1 < argc) dump_bin = argv[++i];
    }

    auto t_start0 = std::chrono::steady_clock::now();
    apply_affinity(affinity, n_threads);
    omp_set_dynamic(0);
    omp_set_num_threads(n_threads);

    omp_sched_t sched_kind = omp_sched_dynamic;
    if (schedule_str == "static") sched_kind = omp_sched_static;
    else if (schedule_str == "guided") sched_kind = omp_sched_guided;
    else sched_kind = omp_sched_dynamic;
    omp_set_schedule(sched_kind, chunk_size > 0 ? chunk_size : 1);

    // Bind OpenMP threads explicitly to physical P-cores [0,2,4,6,8,10] when p_cores_only and N<=6
    #pragma omp parallel
    {
        if (affinity == "p_cores_only" && n_threads <= 6) {
            int tid = omp_get_thread_num();
            SetThreadAffinityMask(GetCurrentThread(), static_cast<DWORD_PTR>(1) << (2 * tid));
        }
    }

    std::vector<ImageBlob> blobs;
    std::vector<uint8_t> pure_rgb_arena;
    int n_base = 0;

    if (mode == "pure_compute") {
        if (raw_rgb_bin.empty()) {
            std::fprintf(stderr, "Missing --raw-bin for pure_compute mode\n");
            return 2;
        }
        if (!read_file_buffered(raw_rgb_bin, pure_rgb_arena)) {
            std::fprintf(stderr, "Failed to read raw RGB bin: %s\n", raw_rgb_bin.c_str());
            return 2;
        }
        const size_t frame_bytes = static_cast<size_t>(CROP_SIZE) * CROP_SIZE * 3;
        n_base = static_cast<int>(pure_rgb_arena.size() / frame_bytes);
    } else {
        if (list_file.empty()) {
            std::fprintf(stderr, "Missing --list for e2e_stb mode\n");
            return 2;
        }
        std::ifstream ifs(list_file);
        if (!ifs) {
            std::fprintf(stderr, "Failed to open list file: %s\n", list_file.c_str());
            return 2;
        }
        std::string line;
        while (std::getline(ifs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            ImageBlob b;
            b.path = line;
            if (storage == "ram_cached") {
                if (!read_file_buffered(b.path, b.data)) {
                    std::fprintf(stderr, "Failed to preload JPEG: %s\n", b.path.c_str());
                    return 3;
                }
            }
            blobs.push_back(std::move(b));
        }
        n_base = static_cast<int>(blobs.size());
    }

    if (n_base <= 0) {
        std::fprintf(stderr, "Zero base images loaded\n");
        return 4;
    }

    int total_work = (limit_items > 0) ? limit_items : (n_base * std::max(1, tiles));
    std::vector<ThreadScratch> scratches(static_cast<size_t>(n_threads));
    for (auto& sc : scratches) sc.ensure(CROP_SIZE, CROP_SIZE);

    auto t_start1 = std::chrono::steady_clock::now();
    double startup_s = std::chrono::duration<double>(t_start1 - t_start0).count();

    const size_t frame_rgb_bytes = static_cast<size_t>(CROP_SIZE) * CROP_SIZE * 3;
    const size_t frame_f32_elems = static_cast<size_t>(CROP_SIZE) * CROP_SIZE * 3;

    auto process_one = [&](int work_idx, int tid, float* dst_ptr) -> double {
        int base_idx = work_idx % n_base;
        ThreadScratch& sc = scratches[static_cast<size_t>(tid)];
        if (mode == "pure_compute") {
            const uint8_t* ptr = pure_rgb_arena.data() + static_cast<size_t>(base_idx) * frame_rgb_bytes;
            return preprocess_rgb_kernel(ptr, CROP_SIZE, CROP_SIZE, sc, dst_ptr);
        }

        const uint8_t* jpg_ptr = nullptr;
        size_t jpg_len = 0;
        std::vector<uint8_t> local_buf;
        if (storage == "ram_cached") {
            jpg_ptr = blobs[static_cast<size_t>(base_idx)].data.data();
            jpg_len = blobs[static_cast<size_t>(base_idx)].data.size();
        } else if (storage == "cold_disk") {
            if (!read_file_unbuffered_win32(blobs[static_cast<size_t>(base_idx)].path, local_buf)) return 0.0;
            jpg_ptr = local_buf.data();
            jpg_len = local_buf.size();
        } else {
            if (!read_file_buffered(blobs[static_cast<size_t>(base_idx)].path, local_buf)) return 0.0;
            jpg_ptr = local_buf.data();
            jpg_len = local_buf.size();
        }

        int w = 0, h = 0, comp = 0;
        unsigned char* decoded = stbi_load_from_memory(
            jpg_ptr, static_cast<int>(jpg_len), &w, &h, &comp, 3
        );
        if (!decoded) return 0.0;
        double s = preprocess_rgb_kernel(decoded, w, h, sc, dst_ptr);
        stbi_image_free(decoded);
        return s;
    };

    // Warm-up discard (only for cached modes so cold_disk stays uncached)
    if (warmup_items > 0 && storage == "ram_cached") {
        int wm = std::min(warmup_items, total_work);
        double warm_sum = 0.0;
        #pragma omp parallel for schedule(runtime) reduction(+:warm_sum)
        for (int i = 0; i < wm; ++i) {
            int tid = omp_get_thread_num();
            warm_sum += process_one(i, tid, nullptr);
        }
        if (warm_sum == -1.23456789e100) std::fprintf(stderr, "warm=%f\n", warm_sum);
    }

    std::vector<float> dump_buffer;
    if (!dump_bin.empty()) {
        dump_buffer.resize(static_cast<size_t>(total_work) * frame_f32_elems);
    }

    auto t_run0 = std::chrono::steady_clock::now();
    double total_checksum = 0.0;

    #pragma omp parallel for schedule(runtime) reduction(+:total_checksum)
    for (int i = 0; i < total_work; ++i) {
        int tid = omp_get_thread_num();
        float* dst_ptr = dump_bin.empty() ? nullptr : (dump_buffer.data() + static_cast<size_t>(i) * frame_f32_elems);
        total_checksum += process_one(i, tid, dst_ptr);
    }

    auto t_run1 = std::chrono::steady_clock::now();
    double steady_s = std::chrono::duration<double>(t_run1 - t_run0).count();

    auto t_td0 = std::chrono::steady_clock::now();
    if (!dump_bin.empty()) {
        FILE* out = std::fopen(dump_bin.c_str(), "wb");
        if (!out) {
            std::fprintf(stderr, "Failed to open dump_bin: %s\n", dump_bin.c_str());
            return 5;
        }
        std::fwrite(dump_buffer.data(), sizeof(float), dump_buffer.size(), out);
        std::fclose(out);
    }
    blobs.clear();
    pure_rgb_arena.clear();
    auto t_td1 = std::chrono::steady_clock::now();
    double teardown_s = std::chrono::duration<double>(t_td1 - t_td0).count();

    std::printf(
        "{\"startup_s\": %.6f, \"steady_state_s\": %.6f, \"teardown_s\": %.6f, \"n_items\": %d, \"checksum\": %.6f}\n",
        startup_s, steady_s, teardown_s, total_work, total_checksum
    );
    return 0;
}
